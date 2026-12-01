//! Edits the next-run configuration; the application locks this panel during a run.
use crate::config::TrainingRunConfig;
pub fn show(ui: &mut egui::Ui, config: &mut TrainingRunConfig) {
    ui.checkbox(&mut config.no_debug_readback, "Disable debug readback (including loss)")
        .on_hover_text("--no-debug-readback\nSkip per-step loss GPU readback and synchronization. The loss chart is unavailable, but densification and saving still work.");
    option_label(ui, "Steps", "--steps", "Optimization step count.");
    ui.add(egui::DragValue::new(&mut config.steps).speed(1.000000));
    option_label(
        ui,
        "Seed",
        "--seed",
        "Random seed (decimal in Editor; CLI also accepts 0x hexadecimal).",
    );
    ui.add(egui::DragValue::new(&mut config.seed).speed(1.000000));
    option_label(ui, "Color LR", "--color-lr", "SH DC color learning rate.");
    ui.add(egui::DragValue::new(&mut config.color_training.sh_dc_learning_rate).speed(0.000100));
    option_label(ui, "Opacity LR", "--opacity-lr", "Opacity learning rate.");
    ui.add(egui::DragValue::new(&mut config.color_training.opacity_learning_rate).speed(0.000100));
    option_label(ui, "Scale LR", "--scale-lr", "Scale learning rate.");
    ui.add(egui::DragValue::new(&mut config.color_training.scale_learning_rate).speed(0.000100));
    option_label(
        ui,
        "Rotation LR",
        "--rotation-lr",
        "Rotation learning rate.",
    );
    ui.add(egui::DragValue::new(&mut config.color_training.rotation_learning_rate).speed(0.000100));
    option_label(
        ui,
        "DSSIM weight",
        "--dssim-weight",
        "DSSIM loss weight in [0, 1].",
    );
    ui.add(egui::DragValue::new(&mut config.color_training.lambda_dssim).speed(0.010000));
    option_label(
        ui,
        "Densify from",
        "--densify-from",
        "Exclusive lower step bound for densification.",
    );
    ui.add(
        egui::DragValue::new(&mut config.densification.schedule.densify_from_step).speed(1.000000),
    );
    option_label(
        ui,
        "Densify until",
        "--densify-until",
        "Exclusive upper step bound for densification and resets.",
    );
    ui.add(
        egui::DragValue::new(&mut config.densification.schedule.densify_until_step).speed(1.000000),
    );
    option_label(
        ui,
        "Densify interval (0 = off)",
        "--densify-interval",
        "Densification period; zero disables it.",
    );
    ui.add(
        egui::DragValue::new(&mut config.densification.schedule.densification_interval)
            .speed(1.000000),
    );
    option_label(
        ui,
        "Opacity reset interval (0 = off)",
        "--opacity-reset-interval",
        "Opacity reset period; zero disables it.",
    );
    ui.add(
        egui::DragValue::new(&mut config.densification.schedule.opacity_reset_interval)
            .speed(1.000000),
    );
    option_label(
        ui,
        "Gradient threshold",
        "--gradient-threshold",
        "Projected gradient threshold.",
    );
    ui.add(egui::DragValue::new(&mut config.densification.gradient_threshold).speed(0.000010));
    option_label(
        ui,
        "Percent dense",
        "--percent-dense",
        "Dense-region threshold fraction.",
    );
    ui.add(egui::DragValue::new(&mut config.densification.percent_dense).speed(0.001000));
    option_label(
        ui,
        "Minimum opacity",
        "--min-opacity",
        "Pruning opacity threshold.",
    );
    ui.add(egui::DragValue::new(&mut config.densification.min_opacity).speed(0.001000));
    option_label(
        ui,
        "Split count",
        "--split-count",
        "Children per split, at least two.",
    );
    ui.add(egui::DragValue::new(&mut config.densification.split_count).speed(1.000000));
    option_label(
        ui,
        "Reset max opacity",
        "--opacity-reset-max",
        "Opacity cap during reset.",
    );
    ui.add(egui::DragValue::new(&mut config.densification.opacity_reset_max).speed(0.001000));
    option_label(
        ui,
        "CPU image cache (images)",
        "--cpu-cache-images",
        "CPU decoded-image slots, including a decode in progress; at least one.",
    );
    ui.add(egui::DragValue::new(&mut config.image_cache.cpu_images).range(1..=100000));
    option_label(
        ui,
        "GPU training cache (images)",
        "--gpu-cache-images",
        "GPU training-image slots; at least one. Editor display uses up to one extra slot.",
    );
    ui.add(egui::DragValue::new(&mut config.image_cache.gpu_images).range(1..=100000));

    let mut limited = config.max_views.is_some();
    if ui
        .checkbox(&mut limited, "Limit training views")
        .on_hover_text("--max-views\nMaximum COLMAP training views; unchecked uses all views.")
        .changed()
    {
        config.max_views = limited.then_some(10);
    }
    if let Some(max) = &mut config.max_views {
        ui.add(egui::DragValue::new(max).range(1..=100000));
    }
    option_label(
        ui,
        "Resolution scale",
        "--resolution-scale",
        "Image dimension multiplier; scales camera intrinsics to match.",
    );
    ui.add(egui::DragValue::new(&mut config.resolution_scale).speed(0.05));
    if let Some(schedule) = &mut config.color_training.position_learning_rate_schedule {
        option_label(
            ui,
            "Position initial LR",
            "--position-lr",
            "Initial position learning rate.",
        );
        ui.add(egui::DragValue::new(&mut schedule.initial).speed(0.000001));
        option_label(
            ui,
            "Position final LR",
            "--position-lr-final",
            "Final position learning rate.",
        );
        ui.add(egui::DragValue::new(&mut schedule.final_).speed(0.0000001));
        option_label(
            ui,
            "Position decay steps",
            "--position-lr-steps",
            "Position LR decay horizon; independent of --steps.",
        );
        ui.add(egui::DragValue::new(&mut schedule.max_steps));
        config.color_training.position_learning_rate = schedule.initial;
    }
}

/// Displays the matching CLI option help when the setting name is hovered.
fn option_label(ui: &mut egui::Ui, label: &str, option: &str, description: &str) {
    ui.label(label)
        .on_hover_text(format!("{option}\n{description}"));
}
