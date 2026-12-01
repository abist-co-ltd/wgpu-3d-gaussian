//! Panel construction and preview input handling. GPU work runs after the UI pass.
use super::*;
impl Editor {
    pub(super) fn draw_ui(
        &mut self,
        raw: egui::RawInput,
        storage_binding_limit: u64,
    ) -> (egui::FullOutput, Action) {
        let egui = self.egui.clone();
        let mut action = Action::None;
        let locked = matches!(self.state, State::Running | State::Paused);
        let validation = self.config.validate().err().map(|e| e.to_string());
        let output = egui.run_ui(raw, |egui| {
            egui::Panel::top("toolbar").show(egui, |ui| {
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(
                            !locked && validation.is_none() && !self.dataset.trim().is_empty(),
                            egui::Button::new("Start new"),
                        )
                        .clicked()
                    {
                        if self.session.is_some() {
                            self.confirm_new = true;
                        } else {
                            action = Action::Start;
                        }
                    }
                    if ui
                        .add_enabled(self.state == State::Running, egui::Button::new("Pause"))
                        .clicked()
                    {
                        self.state = State::Paused;
                        self.dirty = true;
                    }
                    if ui
                        .add_enabled(self.state == State::Paused, egui::Button::new("Resume"))
                        .clicked()
                    {
                        self.state = State::Running;
                    }
                    if ui.add_enabled(locked, egui::Button::new("Stop")).clicked() {
                        self.state = State::Stopped;
                        self.dirty = true;
                    }
                    if ui
                        .add_enabled(
                            self.session.is_some() && !self.output_path.trim().is_empty(),
                            egui::Button::new("Save PLY"),
                        )
                        .clicked()
                    {
                        action = Action::Save;
                    }
                    ui.label(format!("{:?}", self.state));
                });
                if !self.message.is_empty() {
                    ui.label(&self.message);
                }
            });
            if self.confirm_new {
                egui::Window::new("Replace current model?")
                    .collapsible(false)
                    .show(egui, |ui| {
                        ui.label("Save PLY first if you want to retain this model.");
                        if ui.button("Start new run").clicked() {
                            action = Action::Start;
                            self.confirm_new = false;
                        }
                        if ui.button("Cancel").clicked() {
                            self.confirm_new = false;
                        }
                    });
            }
            egui::Panel::left("settings")
                .default_size(280.0)
                .show(egui, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        self.settings_content(ui, locked, &validation);
                    });
                });
            egui::Panel::right("monitor")
                .default_size(260.0)
                .show(egui, |ui| {
                    self.monitor_content(ui, storage_binding_limit);
                });
            egui::CentralPanel::default().show(egui, |ui| {
                self.preview_content(ui);
            });
        });
        (output, action)
    }
    fn settings_content(&mut self, ui: &mut egui::Ui, locked: bool, validation: &Option<String>) {
        ui.heading("Settings");
        ui.add_enabled_ui(!locked, |ui| {
            ui.label("COLMAP directory");
            ui.text_edit_singleline(&mut self.dataset);
            crate::settings::show(ui, &mut self.config);
        });
        if let Some(error) = &validation {
            ui.colored_label(egui::Color32::LIGHT_RED, error);
        }
        ui.separator();
        ui.label("Output PLY");
        ui.text_edit_singleline(&mut self.output_path);
        ui.checkbox(&mut self.auto_save, "Auto-save on completion (next run)");
        ui.small("Save PLY overwrites existing files. Auto-save uses the output path set when training starts.");
    }
    fn monitor_content(&mut self, ui: &mut egui::Ui, storage_binding_limit: u64) {
        ui.heading("Training Monitor");
        if let Some(session) = &self.session {
            ui.label(format!("Step: {} / {}", session.step, session.total_steps));
            ui.add(
                egui::ProgressBar::new(session.step as f32 / session.total_steps as f32)
                    .show_percentage(),
            );
            ui.label(format!("Gaussians: {}", session.count));
            if let Some(loss) = session.loss {
                ui.label(format!("Loss: {loss:.7}"));
            }
            ui.label("History sampling interval");
            ui.add(egui::DragValue::new(&mut self.sample_interval).range(1..=100000));
            egui::ScrollArea::vertical().show(ui, |ui| {
                self.memory_content(ui, session, storage_binding_limit);
                crate::monitor::show(ui, session);
            });
        }
    }
    fn preview_content(&mut self, ui: &mut egui::Ui) {
        ui.heading("Gaussian View");
        ui.small("Free view: drag to orbit · Shift-drag / right-drag to pan · scroll to zoom");
        ui.horizontal(|ui| {
            if let Some(session) = &self.session {
                ui.label("Camera");
                if ui
                    .add(egui::DragValue::new(&mut self.camera).range(0..=session.scenes.len() - 1))
                    .changed()
                {
                    self.dirty = true;
                }
            }
            if ui.checkbox(&mut self.free_view, "Free view").changed() {
                self.dirty = true;
                if self.free_view {
                    self.mode = ViewMode::Render;
                    if let Some(session) = &self.session {
                        self.orbit = Some(OrbitCamera::from_scene(
                            session.scenes[self.camera],
                            session.scene_extent,
                        ));
                    }
                }
            }
            if self.free_view && ui.button("Reset to selected camera").clicked() {
                if let Some(session) = &self.session {
                    self.orbit = Some(OrbitCamera::from_scene(
                        session.scenes[self.camera],
                        session.scene_extent,
                    ));
                    self.dirty = true;
                }
            }
            for (id, label) in [
                (ViewMode::Render, "Render"),
                (ViewMode::GroundTruth, "GT"),
                (ViewMode::Difference, "Difference"),
            ] {
                if ui
                    .add_enabled(
                        !self.free_view || id == ViewMode::Render,
                        egui::Button::new(label).selected(self.mode == id),
                    )
                    .clicked()
                {
                    self.mode = id;
                    self.dirty = true;
                }
            }
            if ui.button("Refresh").clicked() {
                self.dirty = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label("Steps/frame");
            ui.add(egui::DragValue::new(&mut self.steps_per_frame).range(1..=32));
            ui.label("Preview width");
            if ui
                .add(egui::DragValue::new(&mut self.preview_width).range(64..=2048))
                .changed()
            {
                self.dirty = true;
            }
            ui.label("Preview interval");
            ui.add(egui::DragValue::new(&mut self.interval).range(1..=10000));
            if self.mode == ViewMode::Difference {
                ui.label("Gain");
                if ui
                    .add(
                        egui::DragValue::new(&mut self.gain)
                            .range(0.1..=20.0)
                            .speed(0.1),
                    )
                    .changed()
                {
                    self.dirty = true;
                }
            }
        });
        if let Some((id, size)) = self.displayed {
            let available = ui.available_size();
            let scale = (available.x / size.x).min(available.y / size.y).max(0.01);
            let response = ui.add(egui::Image::new((id, size * scale)).sense(egui::Sense::drag()));
            if self.free_view {
                if let Some(camera) = &mut self.orbit {
                    let delta = ui.input(|i| i.pointer.delta());
                    if response.dragged() {
                        if response.dragged_by(egui::PointerButton::Secondary)
                            || ui.input(|i| i.modifiers.shift)
                        {
                            camera.pan([delta.x, delta.y], response.rect.height());
                        } else {
                            camera.orbit([delta.x, delta.y]);
                        }
                        self.dirty = true;
                    }
                    if response.hovered() {
                        let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                        if scroll != 0.0 {
                            camera.zoom(scroll);
                            self.dirty = true;
                        }
                    }
                }
            }
        } else if self.session.is_some() && self.dirty {
            ui.label("Loading preview image...");
        }
    }
    fn memory_content(&self, ui: &mut egui::Ui, session: &Session, storage_binding_limit: u64) {
        // Shared parameter buffers are counted in training, not again in preview.
        let training = session.backend.renderer.tracked_memory(None);
        let optimizer = session.backend.tracked_memory();
        let preview = self.preview_renderer.as_ref().map_or((0, 0), |p| {
            p.tracked_memory(Some(&session.backend.renderer))
        });
        let snapshot = self
            .gpu_preview
            .as_ref()
            .map_or(0, |p| u64::from(p.size().x) * u64::from(p.size().y) * 4);
        let comparison = self
            .comparison
            .as_ref()
            .map_or(0, Comparison::tracked_memory);
        let rows = [
            ("Training renderer", training.0),
            ("Optimizer / loss", optimizer.0),
            (
                "Training / display targets / readback",
                session.trainer.tracked_memory(),
            ),
            ("Preview renderer", preview.0),
            ("Preview snapshot", snapshot),
            ("GT / difference", comparison),
        ];
        ui.collapsing("GPU allocated data (tracked)",|ui| {
 for (label,bytes) in rows {ui.label(format!("{label}: {:.1} MiB",bytes as f64/1048576.0));}
 ui.strong(format!("Total tracked: {:.1} MiB",rows.iter().map(|r|r.1).sum::<u64>() as f64/1048576.0));
 ui.small("Logical resource sizes; excludes driver overhead, surface, egui, and transient allocations. Not resident VRAM.");
 });
        let cache = session.trainer.image_cache_stats();
        ui.label(format!(
            "CPU image cache: {} ready, {} decoding, {:.1} MiB reserved",
            cache.ready_images,
            cache.in_flight_images,
            (cache.ready_bytes + cache.reserved_bytes) as f64 / 1048576.0
        ));
        ui.small("Excludes decoder scratch space and GPU upload staging.");
        let largest = training.1.max(optimizer.1).max(preview.1);
        let limit = storage_binding_limit;
        if limit > 0 && largest as f64 / limit as f64 >= 0.9 {
            ui.colored_label(
                egui::Color32::YELLOW,
                "Large storage buffer: at least 90% of the binding limit",
            );
        }
    }
}
