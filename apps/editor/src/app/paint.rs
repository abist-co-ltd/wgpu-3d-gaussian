//! Uploads egui resources and submits the final surface pass.
use super::*;
impl Editor {
    pub(super) fn paint(&mut self, ctx: &FrameContext<'_>, output: egui::FullOutput) -> Result<()> {
        let jobs = self.egui.tessellate(output.shapes, output.pixels_per_point);
        for (id, deltas) in &output.textures_delta.set {
            for delta in deltas {
                self.painter
                    .update_texture(ctx.gpu.device(), ctx.gpu.queue(), *id, delta);
            }
        }
        let size = ctx.surface.size();
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [size.x, size.y],
            pixels_per_point: output.pixels_per_point,
        };
        let mut encoder = ctx.gpu.create_command_encoder("editor egui");
        let commands = self.painter.update_buffers(
            ctx.gpu.device(),
            ctx.gpu.queue(),
            &mut encoder,
            &jobs,
            &screen,
        );
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("editor panels"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: ctx.view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.painter
                .render(&mut pass.forget_lifetime(), &jobs, &screen);
        }
        ctx.gpu
            .queue()
            .submit(commands.into_iter().chain(Some(encoder.finish())));
        for id in &output.textures_delta.free {
            self.painter.free_texture(id);
        }
        Ok(())
    }
}
