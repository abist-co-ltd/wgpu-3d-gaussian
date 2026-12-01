//! Session lifecycle and preview submissions. The UI thread still owns the GPU queue.
use super::*;
impl Editor {
    pub(super) fn apply_action(&mut self, ctx: &FrameContext<'_>, action: Action) -> Result<()> {
        if action == Action::Start {
            anyhow::ensure!(
                !self.auto_save || !self.output_path.trim().is_empty(),
                "Choose an auto-save path"
            );
            // Keep the current session intact if loading the replacement fails.
            let session =
                pollster::block_on(Session::new(ctx.gpu, Path::new(&self.dataset), self.config))?;
            self.orbit = Some(OrbitCamera::from_scene(
                session.scenes[0],
                session.scene_extent,
            ));
            self.free_view = false;
            self.session = Some(session);
            self.comparison = None;
            self.preview_renderer = None;
            self.state = State::Running;
            self.camera = 0;
            self.dirty = true;
            self.message.clear();
            // Auto-save uses the destination captured at Start, not later edits.
            self.run_output = self.output_path.clone();
            self.run_auto_save = self.auto_save;
        }
        if action == Action::Save {
            if let Some(session) = &self.session {
                pollster::block_on(session.save(ctx.gpu, Path::new(&self.output_path)))?;
                self.message = format!("Saved: {}", self.output_path);
            }
        }
        Ok(())
    }

    pub(super) fn advance_training(&mut self, ctx: &FrameContext<'_>) -> Result<()> {
        if let Some(session) = &mut self.session {
            if self.mode == ViewMode::Render {
                session.trainer.cancel_preview_request();
            }
            // Check the budget between steps; an individual blocking step cannot be interrupted.
            session.sample_interval = self.sample_interval;
            let frame_start = Instant::now();
            for _ in 0..self.steps_per_frame {
                if self.state != State::Running {
                    break;
                }
                if !session.trainer.prepare_next_target(ctx.gpu)? {
                    break;
                }
                let done = pollster::block_on(session.advance(ctx.gpu))?;
                self.dirty |= session.step % self.interval == 0 || done;
                if done {
                    self.state = State::Finished;
                    self.message = "Training complete".into();
                    if self.run_auto_save {
                        pollster::block_on(session.save(ctx.gpu, Path::new(&self.run_output)))?;
                        self.message = format!("Completed and saved: {}", self.run_output);
                    }
                }
                if frame_start.elapsed() >= FRAME_TRAINING_BUDGET {
                    break;
                }
            }
        }
        Ok(())
    }

    pub(super) fn refresh_preview(&mut self, ctx: &FrameContext<'_>) -> Result<()> {
        if let Some(session) = &mut self.session {
            let preview_size = crate::preview::preview_size(session.size, self.preview_width);
            // A snapshot must be submitted before Difference reads it on the same GPU queue.
            if self.dirty && self.mode != ViewMode::GroundTruth {
                if self
                    .gpu_preview
                    .as_ref()
                    .is_none_or(|p| p.size() != preview_size)
                {
                    // Reuse the registration ID so already-built egui shapes remain valid.
                    let previous_id = self.gpu_preview.as_ref().map(GpuPreview::id);
                    self.gpu_preview = Some(GpuPreview::new(
                        ctx.gpu,
                        &mut self.painter,
                        preview_size,
                        previous_id,
                    ));
                }
                let preview = self.gpu_preview.as_ref().unwrap();
                let scene = if self.free_view {
                    self.orbit
                        .as_ref()
                        .map_or(session.scenes[self.camera], OrbitCamera::scene)
                } else {
                    session.scenes[self.camera]
                };
                if self.preview_renderer.is_none() {
                    self.preview_renderer = Some(session.backend.renderer.create_preview(
                        ctx.gpu,
                        scene,
                        preview_size,
                    )?);
                }
                let renderer = self.preview_renderer.as_mut().unwrap();
                renderer.sync_preview(ctx.gpu, &session.backend.renderer, scene, preview_size)?;
                renderer.render_to_texture(ctx.gpu, scene, preview.texture())?;
                if self.mode == ViewMode::Render {
                    self.displayed = Some((
                        preview.id(),
                        egui::vec2(preview_size.x as f32, preview_size.y as f32),
                    ));
                    self.dirty = false;
                }
            }
            if self.dirty {
                if self
                    .comparison
                    .as_ref()
                    .is_none_or(|c| c.size() != preview_size)
                {
                    self.comparison = Some(Comparison::new(ctx.gpu, preview_size)?);
                }
                let comparison = self.comparison.as_mut().unwrap();
                let Some(target) = session.trainer.preview_target(ctx.gpu, self.camera)? else {
                    // Keep dirty so paused sessions also poll the decoder on later frames.
                    self.displayed = None;
                    return Ok(());
                };
                let rendered = self
                    .gpu_preview
                    .as_ref()
                    .map(|p| p.texture().create_view(&Default::default()));
                comparison.render(
                    ctx.gpu,
                    target.texture().view(),
                    rendered.as_ref(),
                    self.mode as u8,
                    self.gain,
                )?;
                let id = if let Some(id) = self.comparison_id {
                    self.painter.update_egui_texture_from_wgpu_texture(
                        ctx.gpu.device(),
                        comparison.view(),
                        wgpu::FilterMode::Linear,
                        id,
                    );
                    id
                } else {
                    let id = self.painter.register_native_texture(
                        ctx.gpu.device(),
                        comparison.view(),
                        wgpu::FilterMode::Linear,
                    );
                    self.comparison_id = Some(id);
                    id
                };
                self.displayed =
                    Some((id, egui::vec2(preview_size.x as f32, preview_size.y as f32)));
                self.dirty = false;
            }
        }
        Ok(())
    }
}
