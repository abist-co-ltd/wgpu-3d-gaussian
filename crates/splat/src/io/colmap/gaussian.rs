use std::collections::HashMap;

use anyhow::{Result, ensure};

use crate::model::{Gaussian3d, SH_COUNT};

use super::ColmapPoint3d;

const SH0: f32 = 0.282_094_8;

/// Controls opacity and the lower bound on nearest-neighbor scale initialization.
#[derive(Clone, Copy, Debug)]
pub struct ColmapGaussianInitializationConfig {
    /// Initial alpha in the open interval `(0, 1)`, converted to a logit.
    pub initial_opacity: f32,
    /// Positive squared-distance floor that keeps log-scales finite.
    pub min_distance_squared: f32,
}

impl Default for ColmapGaussianInitializationConfig {
    fn default() -> Self {
        Self {
            initial_opacity: 0.1,
            min_distance_squared: 1e-7,
        }
    }
}

impl ColmapGaussianInitializationConfig {
    /// Rejects non-finite values, non-positive distances, and endpoint opacities.
    pub fn validate(self) -> Result<Self> {
        ensure!(
            self.initial_opacity.is_finite(),
            "initial opacity must be finite",
        );

        ensure!(
            self.initial_opacity > 0.0 && self.initial_opacity < 1.0,
            "initial opacity must be between \
             zero and one: {}",
            self.initial_opacity,
        );

        ensure!(
            self.min_distance_squared.is_finite(),
            "minimum squared distance \
             must be finite",
        );

        ensure!(
            self.min_distance_squared > 0.0,
            "minimum squared distance \
             must be positive: {}",
            self.min_distance_squared,
        );

        Ok(self)
    }
}

/// Initializes Gaussians in point-ID order using the default opacity and scale floor.
pub fn initialize_gaussians_from_colmap_points(
    points: &HashMap<u64, ColmapPoint3d>,
) -> Result<Vec<Gaussian3d>> {
    initialize_gaussians_from_colmap_points_with_config(
        points,
        ColmapGaussianInitializationConfig::default(),
    )
}

/// Initializes SH DC color and isotropic log-scale from a nonempty point cloud.
///
/// Scale uses the nearest other point, clamped to the configured distance floor.
/// Invalid configuration or positions not representable as finite `f32` are rejected.
pub fn initialize_gaussians_from_colmap_points_with_config(
    points: &HashMap<u64, ColmapPoint3d>,
    config: ColmapGaussianInitializationConfig,
) -> Result<Vec<Gaussian3d>> {
    let config = config.validate()?;

    ensure!(
        !points.is_empty(),
        "cannot initialize Gaussians \
         from an empty COLMAP point cloud",
    );

    // Stable IDs make initialization independent of HashMap iteration order.
    let mut ordered_points = points.values().collect::<Vec<_>>();

    ordered_points.sort_by_key(|point| point.id);

    let positions = ordered_points
        .iter()
        .map(|point| position_to_f32(point))
        .collect::<Result<Vec<_>>>()?;

    let tree = KdTree::new(&positions);

    let opacity = inverse_sigmoid(config.initial_opacity);

    let mut gaussians = Vec::with_capacity(ordered_points.len());

    for (point_index, point) in ordered_points.iter().enumerate() {
        let nearest_distance_squared = tree
            .nearest_distance_squared(point_index)
            .unwrap_or(config.min_distance_squared)
            .max(config.min_distance_squared);

        // Store log(sqrt(distance_squared)); the floor prevents log(0).
        let log_scale = 0.5 * nearest_distance_squared.ln();

        ensure!(
            log_scale.is_finite(),
            "COLMAP point {} produced \
             non-finite scale from \
             squared distance {}",
            point.id,
            nearest_distance_squared,
        );

        let mut sh = [0.0_f32; SH_COUNT];

        ensure!(
            SH_COUNT >= 3,
            "Gaussian SH storage must contain \
             at least three DC coefficients",
        );

        for (coefficient, channel) in sh[..3].iter_mut().zip(point.color) {
            let rgb = f32::from(channel) / 255.0;

            *coefficient = rgb_to_sh(rgb);
        }

        let gaussian = Gaussian3d {
            position: positions[point_index],

            opacity,

            scale: [log_scale, log_scale, log_scale],

            _pad0: 0,

            // The GPU ABI stores quaternions in wxyz order.
            rotation: [1.0, 0.0, 0.0, 0.0],

            sh,
        };

        ensure_gaussian_is_finite(point.id, &gaussian)?;

        gaussians.push(gaussian);
    }

    Ok(gaussians)
}

fn position_to_f32(point: &ColmapPoint3d) -> Result<[f32; 3]> {
    let mut position = [0.0_f32; 3];

    for (component, value) in position.iter_mut().zip(point.position) {
        ensure!(
            value.is_finite(),
            "COLMAP point {} has non-finite \
             position: {:?}",
            point.id,
            point.position,
        );

        let converted = value as f32;

        ensure!(
            converted.is_finite(),
            "COLMAP point {} position \
             cannot be represented as f32: {:?}",
            point.id,
            point.position,
        );

        *component = converted;
    }

    Ok(position)
}

fn rgb_to_sh(rgb: f32) -> f32 {
    (rgb - 0.5) / SH0
}

fn inverse_sigmoid(value: f32) -> f32 {
    (value / (1.0 - value)).ln()
}

fn ensure_gaussian_is_finite(point_id: u64, gaussian: &Gaussian3d) -> Result<()> {
    ensure!(
        gaussian
            .position
            .iter()
            .chain(std::iter::once(&gaussian.opacity,),)
            .chain(gaussian.scale.iter())
            .chain(gaussian.rotation.iter())
            .chain(gaussian.sh.iter())
            .all(|value| value.is_finite()),
        "COLMAP point {point_id} produced \
         a non-finite Gaussian",
    );

    Ok(())
}

struct KdTree<'a> {
    positions: &'a [[f32; 3]],
    root: Option<Box<KdNode>>,
}

struct KdNode {
    point_index: usize,
    axis: u8,
    left: Option<Box<KdNode>>,
    right: Option<Box<KdNode>>,
}

impl<'a> KdTree<'a> {
    fn new(positions: &'a [[f32; 3]]) -> Self {
        let mut indices = (0..positions.len()).collect::<Vec<_>>();

        let root = KdNode::build(positions, &mut indices);

        Self { positions, root }
    }

    fn nearest_distance_squared(&self, query_index: usize) -> Option<f32> {
        if self.positions.len() < 2 {
            return None;
        }

        let mut best = f32::INFINITY;

        self.search(self.root.as_deref(), query_index, &mut best);

        if best.is_finite() { Some(best) } else { None }
    }

    fn search(&self, node: Option<&KdNode>, query_index: usize, best: &mut f32) {
        let Some(node) = node else {
            return;
        };

        let query = self.positions[query_index];

        let point = self.positions[node.point_index];

        if node.point_index != query_index {
            let distance_squared = squared_distance(query, point);

            if distance_squared < *best {
                *best = distance_squared;
            }
        }

        let axis = usize::from(node.axis);

        let axis_delta = query[axis] - point[axis];

        let (near, far) = if axis_delta <= 0.0 {
            (node.left.as_deref(), node.right.as_deref())
        } else {
            (node.right.as_deref(), node.left.as_deref())
        };

        self.search(near, query_index, best);

        // Search the opposite branch when its splitting plane is closer than the current best candidate.
        if axis_delta * axis_delta <= *best {
            self.search(far, query_index, best);
        }
    }
}

impl KdNode {
    fn build(positions: &[[f32; 3]], indices: &mut [usize]) -> Option<Box<Self>> {
        if indices.is_empty() {
            return None;
        }

        let axis = largest_extent_axis(positions, indices);

        let middle_index = indices.len() / 2;

        indices.select_nth_unstable_by(middle_index, |lhs, rhs| {
            positions[*lhs][axis]
                .total_cmp(&positions[*rhs][axis])
                .then_with(|| lhs.cmp(rhs))
        });

        let (left_indices, middle_and_right) = indices.split_at_mut(middle_index);

        let (middle, right_indices) = middle_and_right
            .split_first_mut()
            .expect("middle element must exist");

        let point_index = *middle;

        Some(Box::new(Self {
            point_index,

            axis: u8::try_from(axis).expect("3D axis fits u8"),

            left: Self::build(positions, left_indices),

            right: Self::build(positions, right_indices),
        }))
    }
}

fn largest_extent_axis(positions: &[[f32; 3]], indices: &[usize]) -> usize {
    let mut minimum = [f32::INFINITY; 3];

    let mut maximum = [f32::NEG_INFINITY; 3];

    for &index in indices {
        let position = positions[index];

        for axis in 0..3 {
            minimum[axis] = minimum[axis].min(position[axis]);

            maximum[axis] = maximum[axis].max(position[axis]);
        }
    }

    let extents = [
        maximum[0] - minimum[0],
        maximum[1] - minimum[1],
        maximum[2] - minimum[2],
    ];

    let mut largest_axis = 0;

    for axis in 1..3 {
        if extents[axis] > extents[largest_axis] {
            largest_axis = axis;
        }
    }

    largest_axis
}

fn squared_distance(lhs: [f32; 3], rhs: [f32; 3]) -> f32 {
    let x = lhs[0] - rhs[0];

    let y = lhs[1] - rhs[1];

    let z = lhs[2] - rhs[2];

    x * x + y * y + z * z
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(id: u64, position: [f64; 3], color: [u8; 3]) -> ColmapPoint3d {
        ColmapPoint3d {
            id,
            position,
            color,
            error: 0.0,
            track: Vec::new(),
        }
    }

    #[test]
    fn kd_tree_matches_brute_force() {
        let positions = vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.0, 0.0, 4.0],
            [1.0, 1.0, 1.0],
        ];

        let tree = KdTree::new(&positions);

        for query_index in 0..positions.len() {
            let expected = positions
                .iter()
                .enumerate()
                .filter(|(index, _)| *index != query_index)
                .map(|(_, position)| squared_distance(positions[query_index], *position))
                .fold(f32::INFINITY, f32::min);

            let actual = tree.nearest_distance_squared(query_index).unwrap();

            assert_eq!(actual, expected, "query index {query_index}",);
        }
    }

    #[test]
    fn initializes_gaussians_in_point_id_order() -> Result<()> {
        let points = HashMap::from([
            (20, point(20, [2.0, 0.0, 0.0], [255, 255, 255])),
            (10, point(10, [0.0, 0.0, 0.0], [0, 0, 0])),
        ]);

        let gaussians = initialize_gaussians_from_colmap_points(&points)?;

        assert_eq!(gaussians.len(), 2,);

        assert_eq!(gaussians[0].position, [0.0, 0.0, 0.0],);

        assert_eq!(gaussians[1].position, [2.0, 0.0, 0.0],);

        let expected_scale = 2.0_f32.ln();

        for gaussian in &gaussians {
            assert_eq!(
                gaussian.scale,
                [expected_scale, expected_scale, expected_scale,],
            );

            assert_eq!(gaussian.rotation, [1.0, 0.0, 0.0, 0.0],);

            assert!((gaussian.opacity - inverse_sigmoid(0.1)).abs() <= 1e-6,);
        }

        assert!(gaussians[0].sh[0] < 0.0,);

        assert!(gaussians[1].sh[0] > 0.0,);

        Ok(())
    }

    #[test]
    fn duplicate_points_use_minimum_scale() -> Result<()> {
        let points = HashMap::from([
            (1, point(1, [1.0, 2.0, 3.0], [128, 128, 128])),
            (2, point(2, [1.0, 2.0, 3.0], [128, 128, 128])),
        ]);

        let config = ColmapGaussianInitializationConfig {
            initial_opacity: 0.1,
            min_distance_squared: 1e-7,
        };

        let gaussians = initialize_gaussians_from_colmap_points_with_config(&points, config)?;

        let expected_scale = 0.5 * 1e-7_f32.ln();

        for gaussian in gaussians {
            assert_eq!(
                gaussian.scale,
                [expected_scale, expected_scale, expected_scale,],
            );
        }

        Ok(())
    }

    #[test]
    fn initializes_single_point() -> Result<()> {
        let points = HashMap::from([(1, point(1, [0.0, 0.0, 0.0], [255, 0, 0]))]);

        let gaussians = initialize_gaussians_from_colmap_points(&points)?;

        assert_eq!(gaussians.len(), 1,);

        assert!(gaussians[0].scale.iter().all(|value| value.is_finite()),);

        Ok(())
    }

    #[test]
    fn rejects_empty_point_cloud() {
        let points = HashMap::new();

        assert!(initialize_gaussians_from_colmap_points(&points,).is_err(),);
    }

    #[test]
    fn rejects_invalid_initial_opacity() {
        let config = ColmapGaussianInitializationConfig {
            initial_opacity: 1.0,
            ..Default::default()
        };

        assert!(config.validate().is_err(),);
    }
}
