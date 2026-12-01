//! COLMAP training command-line options and help.

use std::{
    env,
    ffi::{OsStr, OsString},
    fmt::{Display, Write},
    path::PathBuf,
    str::FromStr,
};

use anyhow::{Context, Result, bail, ensure};
use backend::training::PositionLearningRateSchedule;

use crate::config::TrainingRunConfig;

#[derive(Debug)]
pub(crate) struct TrainArguments {
    pub(crate) dataset_directory: PathBuf,
    pub(crate) output_directory: PathBuf,
    pub(crate) config: TrainingRunConfig,
}

/// Prints help without starting training, or parses the original two positional paths.
pub(crate) fn parse_arguments() -> Result<Option<TrainArguments>> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    if args
        .iter()
        .any(|arg| arg.as_os_str() == OsStr::new("--help") || arg.as_os_str() == OsStr::new("-h"))
    {
        print!("{}", help());
        return Ok(None);
    }
    parse_arguments_from(args).map(Some)
}

fn parse_arguments_from(args: impl IntoIterator<Item = OsString>) -> Result<TrainArguments> {
    let mut config = TrainingRunConfig::default();
    let mut paths = Vec::with_capacity(2);
    let mut args = args.into_iter();

    while let Some(argument) = args.next() {
        match argument.to_str() {
            Some("--cpu-cache-images") => {
                config.image_cache.cpu_images = value(&mut args, "--cpu-cache-images")?
            }
            Some("--gpu-cache-images") => {
                config.image_cache.gpu_images = value(&mut args, "--gpu-cache-images")?
            }
            Some("--steps") => config.steps = value(&mut args, "--steps")?,
            Some("--log-interval") => config.log_interval = value(&mut args, "--log-interval")?,
            Some("--no-debug-readback") => config.no_debug_readback = true,
            Some("--seed") => config.seed = seed(&mut args)?,
            Some("--max-views") => config.max_views = Some(value(&mut args, "--max-views")?),
            Some("--resolution-scale") => {
                config.resolution_scale = value(&mut args, "--resolution-scale")?
            }
            Some("--color-lr") => {
                config.color_training.sh_dc_learning_rate = value(&mut args, "--color-lr")?
            }
            Some("--opacity-lr") => {
                config.color_training.opacity_learning_rate = value(&mut args, "--opacity-lr")?
            }
            Some("--position-lr") => {
                let initial = value(&mut args, "--position-lr")?;
                config.color_training.position_learning_rate = initial;
                position_schedule(&mut config).initial = initial;
            }
            Some("--position-lr-final") => {
                position_schedule(&mut config).final_ = value(&mut args, "--position-lr-final")?
            }
            Some("--position-lr-steps") => {
                position_schedule(&mut config).max_steps = value(&mut args, "--position-lr-steps")?
            }
            Some("--scale-lr") => {
                config.color_training.scale_learning_rate = value(&mut args, "--scale-lr")?
            }
            Some("--rotation-lr") => {
                config.color_training.rotation_learning_rate = value(&mut args, "--rotation-lr")?
            }
            Some("--dssim-weight") => {
                config.color_training.lambda_dssim = value(&mut args, "--dssim-weight")?
            }
            Some("--densify-from") => {
                config.densification.schedule.densify_from_step =
                    value(&mut args, "--densify-from")?
            }
            Some("--densify-until") => {
                config.densification.schedule.densify_until_step =
                    value(&mut args, "--densify-until")?
            }
            Some("--densify-interval") => {
                config.densification.schedule.densification_interval =
                    value(&mut args, "--densify-interval")?
            }
            Some("--opacity-reset-interval") => {
                config.densification.schedule.opacity_reset_interval =
                    value(&mut args, "--opacity-reset-interval")?
            }
            Some("--gradient-threshold") => {
                config.densification.gradient_threshold = value(&mut args, "--gradient-threshold")?
            }
            Some("--percent-dense") => {
                config.densification.percent_dense = value(&mut args, "--percent-dense")?
            }
            Some("--min-opacity") => {
                config.densification.min_opacity = value(&mut args, "--min-opacity")?
            }
            Some("--split-count") => {
                config.densification.split_count = value(&mut args, "--split-count")?
            }
            Some("--opacity-reset-max") => {
                config.densification.opacity_reset_max = value(&mut args, "--opacity-reset-max")?
            }
            Some(option) if option.starts_with('-') => {
                bail!("unknown option: {option}; use --help to list options")
            }
            _ => {
                ensure!(
                    paths.len() < 2,
                    "too many positional arguments; use --help for usage"
                );
                paths.push(PathBuf::from(argument));
            }
        }
    }

    ensure!(
        paths.len() == 2,
        "usage: train_colmap <colmap-scene> <output-directory> [OPTIONS]; use --help for options"
    );
    let output_directory = paths.pop().expect("two positional paths were checked");
    let dataset_directory = paths.pop().expect("two positional paths were checked");

    Ok(TrainArguments {
        dataset_directory,
        output_directory,
        config: config.validate()?,
    })
}

fn position_schedule(config: &mut TrainingRunConfig) -> &mut PositionLearningRateSchedule {
    config
        .color_training
        .position_learning_rate_schedule
        .as_mut()
        .expect("the default 3DGS training config always has a position schedule")
}

fn value<T>(args: &mut impl Iterator<Item = OsString>, option: &str) -> Result<T>
where
    T: FromStr,
    T::Err: Display,
{
    let raw = args
        .next()
        .with_context(|| format!("{option} requires a value"))?
        .into_string()
        .map_err(|_| anyhow::anyhow!("{option} requires a UTF-8 value"))?;
    raw.parse()
        .map_err(|error| anyhow::anyhow!("invalid {option} value {raw}: {error}"))
}

fn seed(args: &mut impl Iterator<Item = OsString>) -> Result<u64> {
    let raw: String = value(args, "--seed")?;
    match raw.strip_prefix("0x") {
        Some(hex) => u64::from_str_radix(hex, 16),
        None => raw.parse(),
    }
    .with_context(|| format!("invalid --seed value {raw}"))
}

fn help_option(out: &mut String, name: &str, description: &str, default: impl Display) {
    writeln!(
        out,
        "  --{name} VALUE\n      {description} [default: {default}]"
    )
    .expect("writing into String cannot fail");
}

pub(crate) fn help() -> String {
    let c = TrainingRunConfig::default();
    let d = c.densification;
    let lr = c.color_training;
    let pos = lr
        .position_learning_rate_schedule
        .expect("default schedule");
    let mut out = String::from(
        "Usage: train_colmap <colmap-scene> <output-directory> [OPTIONS]\n\n\
         The two positional paths are unchanged. Options use separate values.\n\
         Run without options to preserve the previous 30,000-step training behavior.\n\n\
         Options:\n  -h, --help\n      Print help without loading a dataset or GPU.\n",
    );
    help_option(
        &mut out,
        "cpu-cache-images",
        "CPU decoded-image slots, including a decode in progress; at least one.",
        c.image_cache.cpu_images,
    );
    help_option(
        &mut out,
        "gpu-cache-images",
        "GPU training-image slots; at least one. Editor display uses up to one extra slot.",
        c.image_cache.gpu_images,
    );
    help_option(&mut out, "steps", "Optimization step count.", c.steps);
    help_option(
        &mut out,
        "log-interval",
        "Progress log interval; the final step is always logged.",
        c.log_interval,
    );
    writeln!(
        &mut out,
        "  --no-debug-readback\n      Skip per-step loss GPU readback and synchronization (loss logs unavailable). [default: false]"
    )
    .expect("writing into String cannot fail");
    help_option(
        &mut out,
        "seed",
        "Random seed (decimal or 0x hexadecimal).",
        c.seed,
    );
    help_option(
        &mut out,
        "max-views",
        "Maximum COLMAP training views.",
        "all",
    );
    help_option(
        &mut out,
        "resolution-scale",
        "Image dimension multiplier; scales camera intrinsics to match.",
        c.resolution_scale,
    );
    help_option(
        &mut out,
        "color-lr",
        "SH DC color learning rate.",
        lr.sh_dc_learning_rate,
    );
    help_option(
        &mut out,
        "opacity-lr",
        "Opacity learning rate.",
        lr.opacity_learning_rate,
    );
    help_option(
        &mut out,
        "position-lr",
        "Initial position learning rate.",
        pos.initial,
    );
    help_option(
        &mut out,
        "position-lr-final",
        "Final position learning rate.",
        pos.final_,
    );
    help_option(
        &mut out,
        "position-lr-steps",
        "Position LR decay horizon; independent of --steps.",
        pos.max_steps,
    );
    help_option(
        &mut out,
        "scale-lr",
        "Scale learning rate.",
        lr.scale_learning_rate,
    );
    help_option(
        &mut out,
        "rotation-lr",
        "Rotation learning rate.",
        lr.rotation_learning_rate,
    );
    help_option(
        &mut out,
        "dssim-weight",
        "DSSIM loss weight in [0, 1].",
        lr.lambda_dssim,
    );
    help_option(
        &mut out,
        "densify-from",
        "Exclusive lower step bound for densification.",
        d.schedule.densify_from_step,
    );
    help_option(
        &mut out,
        "densify-until",
        "Exclusive upper step bound for densification and resets.",
        d.schedule.densify_until_step,
    );
    help_option(
        &mut out,
        "densify-interval",
        "Densification period; zero disables it.",
        d.schedule.densification_interval,
    );
    help_option(
        &mut out,
        "opacity-reset-interval",
        "Opacity reset period; zero disables it.",
        d.schedule.opacity_reset_interval,
    );
    help_option(
        &mut out,
        "gradient-threshold",
        "Projected gradient threshold.",
        d.gradient_threshold,
    );
    help_option(
        &mut out,
        "percent-dense",
        "Dense-region threshold fraction.",
        d.percent_dense,
    );
    help_option(
        &mut out,
        "min-opacity",
        "Pruning opacity threshold.",
        d.min_opacity,
    );
    help_option(
        &mut out,
        "split-count",
        "Children per split, at least two.",
        d.split_count,
    );
    help_option(
        &mut out,
        "opacity-reset-max",
        "Opacity cap during reset.",
        d.opacity_reset_max,
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<TrainArguments> {
        parse_arguments_from(args.iter().map(|arg| OsString::from(*arg)))
    }

    #[test]
    fn no_debug_readback_is_opt_in() {
        let normal = parse(&["scene", "out"]).unwrap();
        assert!(!normal.config.no_debug_readback);

        let no_readback = parse(&["scene", "out", "--no-debug-readback"]).unwrap();
        assert!(no_readback.config.no_debug_readback);
        assert!(help().contains("--no-debug-readback"));
        assert!(parse(&["scene", "out", "--no-debug-readback", "false"]).is_err());
    }

    #[test]
    fn existing_positional_invocation_preserves_defaults() {
        let args = parse(&["scene", "output"]).unwrap();
        assert_eq!(args.dataset_directory, PathBuf::from("scene"));
        assert_eq!(args.output_directory, PathBuf::from("output"));
        let c = args.config;
        assert_eq!(c.steps, 30_000);
        assert_eq!(c.log_interval, 100);
        assert_eq!(c.seed, 42);
        assert_eq!(c.max_views, None);
        assert_eq!(c.resolution_scale, 1.0);
        assert_eq!(c.color_training.sh_dc_learning_rate, 0.0025);
        assert_eq!(c.color_training.opacity_learning_rate, 0.05);
        assert_eq!(
            c.color_training
                .position_learning_rate_schedule
                .unwrap()
                .max_steps,
            30_000
        );
        assert_eq!(
            c.densification.schedule,
            backend::training::DensificationSchedule::default()
        );
        c.densification_config(2.0).unwrap();
    }

    #[test]
    fn overrides_steps_logging_seed_and_view_count() {
        let args = parse(&[
            "--steps",
            "500",
            "scene",
            "--log-interval",
            "60",
            "output",
            "--seed",
            "0x2a",
            "--max-views",
            "8",
        ])
        .unwrap();
        assert_eq!(args.config.steps, 500);
        assert_eq!(args.config.log_interval, 60);
        assert_eq!(args.config.seed, 42);
        assert_eq!(args.config.max_views, Some(8));
    }

    #[test]
    fn overrides_resolution_scale() {
        let args = parse(&["scene", "out", "--resolution-scale", "0.5"]).unwrap();
        assert_eq!(args.config.resolution_scale, 0.5);
    }

    #[test]
    fn overrides_learning_rates_and_schedule_independently() {
        let args = parse(&[
            "scene",
            "out",
            "--steps",
            "100",
            "--position-lr",
            "0.0003",
            "--position-lr-final",
            "0.000003",
            "--position-lr-steps",
            "2500",
            "--color-lr",
            "0.004",
            "--opacity-lr",
            "0.04",
            "--scale-lr",
            "0.006",
            "--rotation-lr",
            "0.002",
            "--dssim-weight",
            "0.15",
        ])
        .unwrap();
        let c = args.config.color_training;
        let position = c.position_learning_rate_schedule.unwrap();
        assert_eq!(position.initial, 0.0003);
        assert_eq!(position.final_, 0.000003);
        assert_eq!(position.max_steps, 2500);
        assert_eq!(c.position_learning_rate, position.initial);
        assert_eq!(c.sh_dc_learning_rate, 0.004);
        assert_eq!(c.opacity_learning_rate, 0.04);
        assert_eq!(c.scale_learning_rate, 0.006);
        assert_eq!(c.rotation_learning_rate, 0.002);
        assert_eq!(c.lambda_dssim, 0.15);
    }

    #[test]
    fn overrides_densification_settings() {
        let args = parse(&[
            "scene",
            "out",
            "--densify-from",
            "10",
            "--densify-until",
            "350",
            "--densify-interval",
            "25",
            "--opacity-reset-interval",
            "50",
            "--gradient-threshold",
            "0.0004",
            "--percent-dense",
            "0.02",
            "--min-opacity",
            "0.01",
            "--split-count",
            "3",
            "--opacity-reset-max",
            "0.02",
        ])
        .unwrap();
        let d = args.config.densification_config(5.0).unwrap();
        assert_eq!(d.schedule.densify_from_step, 10);
        assert_eq!(d.schedule.densify_until_step, 350);
        assert_eq!(d.schedule.densification_interval, 25);
        assert_eq!(d.schedule.opacity_reset_interval, 50);
        assert_eq!(d.gradient_threshold, 0.0004);
        assert_eq!(d.percent_dense, 0.02);
        assert_eq!(d.min_opacity, 0.01);
        assert_eq!(d.split_count, 3);
        assert_eq!(d.opacity_reset_max, 0.02);
        assert_eq!(d.scene_extent, 5.0);
    }

    #[test]
    fn rejects_invalid_or_incomplete_options() {
        for case in [
            vec!["scene", "out", "--steps", "0"],
            vec!["scene", "out", "--log-interval", "0"],
            vec!["scene", "out", "--max-views", "0"],
            vec!["scene", "out", "--resolution-scale", "0"],
            vec!["scene", "out", "--resolution-scale", "-0.25"],
            vec!["scene", "out", "--resolution-scale", "NaN"],
            vec!["scene", "out", "--resolution-scale", "inf"],
            vec!["scene", "out", "--resolution-scale"],
            vec!["scene", "out", "--position-lr-steps", "0"],
            vec!["scene", "out", "--split-count", "1"],
            vec!["scene", "out", "--dssim-weight", "1.2"],
            vec!["scene", "out", "--opacity-lr", "-0.1"],
            vec!["scene", "out", "--gradient-threshold", "NaN"],
            vec!["scene", "out", "--steps"],
            vec!["scene", "out", "--missing-option", "1"],
            vec!["scene", "out", "extra"],
            vec!["scene"],
        ] {
            assert!(
                parse(&case).is_err(),
                "accepted invalid arguments: {case:?}"
            );
        }
    }

    #[test]
    fn help_includes_options_and_existing_positional_paths() {
        let text = help();
        assert!(text.contains("<colmap-scene> <output-directory>"));
        assert!(text.contains("--steps"));
        assert!(text.contains("--log-interval"));
        assert!(text.contains("--position-lr-steps"));
        assert!(text.contains("--resolution-scale"));
        assert!(text.contains("--densify-interval"));
    }
}

#[cfg(test)]
mod cache_option_tests {
    use super::*;
    #[test]
    fn parses_cache_limits_and_rejects_zero_or_missing_values() {
        let parse = |args: &[&str]| parse_arguments_from(args.iter().map(OsString::from));
        let defaults = parse(&["scene", "out"]).unwrap().config.image_cache;
        assert_eq!((defaults.cpu_images, defaults.gpu_images), (4, 2));
        let configured = parse(&[
            "scene",
            "out",
            "--cpu-cache-images",
            "1",
            "--gpu-cache-images",
            "8",
        ])
        .unwrap()
        .config
        .image_cache;
        assert_eq!((configured.cpu_images, configured.gpu_images), (1, 8));
        for flag in ["--cpu-cache-images", "--gpu-cache-images"] {
            assert!(parse(&["scene", "out", flag, "0"]).is_err());
            assert!(parse(&["scene", "out", flag]).is_err());
            assert!(parse(&["scene", "out", flag, "-1"]).is_err());
            assert!(help().contains(flag));
        }
    }
}
