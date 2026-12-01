//! Bounded CPU-side history. Reading these metrics never submits GPU work.
use crate::session::Session;
use std::collections::VecDeque;

pub struct Sample {
    pub step: u32,
    pub count: usize,
    pub loss: Option<f32>,
    pub rate: f64,
}
#[derive(Default)]
pub struct Monitor {
    pub samples: VecDeque<Sample>,
    pub events: VecDeque<(u32, String)>,
    pub seconds: f64,
}
impl Monitor {
    pub fn event(&mut self, step: u32, text: String) {
        self.events.push_back((step, text));
        if self.events.len() > 128 {
            self.events.pop_front();
        }
    }
    pub fn record(
        &mut self,
        step: u32,
        count: usize,
        loss: Option<f32>,
        duration: f64,
        interval: u32,
        event: bool,
        done: bool,
    ) {
        self.seconds += duration;
        // Preserve population events even when they fall between periodic samples.
        if step == 1 || step % interval.max(1) == 0 || event || done {
            let rate = step as f64 / self.seconds.max(1e-9);
            self.samples.push_back(Sample {
                step,
                count,
                loss,
                rate,
            });
            if self.samples.len() > 1024 {
                self.samples.pop_front();
            }
        }
    }
}
pub fn show(ui: &mut egui::Ui, session: &Session) {
    let m = &session.monitor;
    ui.label(format!("Training processing: {:.1} s", m.seconds));
    ui.small("Includes training waits and population updates; excludes preview and pause.");
    let rates = session.learning_rates();
    ui.collapsing("Current learning rates", |ui| {
        for (label, value) in [
            ("Position", rates.position_learning_rate),
            ("Color", rates.sh_dc_learning_rate),
            ("Opacity", rates.opacity_learning_rate),
            ("Scale", rates.scale_learning_rate),
            ("Rotation", rates.rotation_learning_rate),
        ] {
            ui.label(format!("{label}: {value:.6e}"));
        }
        ui.small("Rates used in the last completed update; initial values at step 0.");
    });
    if session.loss_observation_enabled() {
        let losses = m
            .samples
            .iter()
            .filter_map(|s| s.loss.map(|loss| (s.step, f64::from(loss))))
            .collect::<Vec<_>>();
        plot(ui, "Loss", &losses);
    } else {
        ui.separator();
        ui.label("Loss");
        ui.small("Unavailable: debug readback is disabled.");
    }
    for (title, values) in [
        (
            "Gaussians",
            m.samples
                .iter()
                .map(|s| (s.step, s.count as f64))
                .collect::<Vec<(u32, f64)>>(),
        ),
        (
            "Average training steps/s",
            m.samples
                .iter()
                .map(|s| (s.step, s.rate))
                .collect::<Vec<(u32, f64)>>(),
        ),
    ] {
        plot(ui, title, &values);
    }
    ui.collapsing("Population events (last 128)", |ui| {
        for (step, event) in m.events.iter().rev() {
            ui.label(format!("Step {step}: {event}"));
        }
    });
}
fn plot(ui: &mut egui::Ui, title: &str, values: &[(u32, f64)]) {
    ui.separator();
    ui.label(title);
    if values.is_empty() {
        ui.label("Waiting for samples");
        return;
    }
    let (rect, response) =
        ui.allocate_exact_size(egui::vec2(ui.available_width(), 90.0), egui::Sense::hover());
    let min = values.iter().map(|v| v.1).fold(f64::INFINITY, f64::min);
    let max = values.iter().map(|v| v.1).fold(f64::NEG_INFINITY, f64::max);
    let start = values[0].0;
    let end = values[values.len() - 1].0;
    let points: Vec<_> = values
        .iter()
        .map(|(step, value)| {
            egui::pos2(
                rect.left() + rect.width() * (*step - start) as f32 / (end - start).max(1) as f32,
                rect.bottom() - rect.height() * ((value - min) / (max - min).max(1e-12)) as f32,
            )
        })
        .collect();
    if points.len() > 1 {
        ui.painter().add(egui::Shape::line(
            points,
            egui::Stroke::new(1.5, egui::Color32::LIGHT_BLUE),
        ));
    }
    if let Some(pointer) = response.hover_pos() {
        let step = start as f64
            + ((pointer.x - rect.left()) / rect.width().max(1.0)) as f64 * (end - start) as f64;
        if let Some(sample) = values.iter().min_by(|a, b| {
            (a.0 as f64 - step)
                .abs()
                .total_cmp(&(b.0 as f64 - step).abs())
        }) {
            response.on_hover_text(format!("Step {}: {:.6}", sample.0, sample.1));
        }
    }
    ui.small(format!("Steps {start}–{end} · range {min:.5}–{max:.5}"));
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn records_population_events_between_regular_samples() {
        let mut m = Monitor::default();
        m.record(1, 10, Some(0.5), 0.1, 100, false, false);
        m.record(2, 20, Some(0.4), 0.1, 100, true, false);
        m.record(3, 20, Some(0.3), 0.1, 100, false, true);
        assert_eq!(
            m.samples.iter().map(|s| s.step).collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
    }
    #[test]
    fn history_keeps_timing_samples_without_loss_observation() {
        let mut m = Monitor::default();
        m.record(1, 10, None, 0.1, 1, false, false);
        assert_eq!(m.samples.len(), 1);
        assert!(m.samples[0].loss.is_none());
        assert_eq!(m.samples[0].count, 10);
    }

    #[test]
    fn bounds_history_and_event_memory() {
        let mut m = Monitor::default();
        for step in 1..=2000 {
            m.record(step, 10, Some(0.1), 0.01, 1, false, false);
            m.event(step, String::from("reset"));
        }
        assert_eq!(m.samples.len(), 1024);
        assert_eq!(m.events.len(), 128);
        assert_eq!(m.samples.back().unwrap().step, 2000);
    }
}
