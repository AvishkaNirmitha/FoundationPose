import os
import time
import cv2
import numpy as np
import pyrealsense2 as rs
import torch
from transformers import Sam3TrackerVideoModel, Sam3TrackerVideoProcessor
from PIL import Image

def main():
    print("=" * 60)
    print("  SAM3 TRUE REAL-TIME TRACKING")
    print("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading SAM3 Tracker from Hugging Face on {device}...")
    
    processor = Sam3TrackerVideoProcessor.from_pretrained("facebook/sam3")
    model = Sam3TrackerVideoModel.from_pretrained("facebook/sam3").to(device, dtype=torch.bfloat16)
    print("SAM3 loaded successfully!")

    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    align = rs.align(rs.stream.color)
    
    print("Starting RealSense camera...")
    pipeline.start(cfg)
    
    print("Warming up camera...")
    for _ in range(30):
        pipeline.wait_for_frames()

    MAX_FRAMES = 1000  # Supports ~33 seconds of continuous tracking at 30fps
    print(f"\n[1/3] Pre-allocating streaming buffer ({MAX_FRAMES} frames max)...")
    
    # We initialize the session with dummy frames.
    # The real-time loop will dynamically inject the live camera frames into the session memory!
    dummy_video = [Image.new("RGB", (640, 480)) for _ in range(MAX_FRAMES)]
    
    inference_session = processor.init_video_session(
        video=dummy_video,
        inference_device=device,
        processing_device="cpu",
        video_storage_device="cpu",
        dtype=torch.bfloat16,
    )

    print("\n[2/3] Click Selection")
    print("Click on the object in the camera feed to start tracking.")
    
    click_point = None
    def mouse_cb(event, x, y, flags, param):
        nonlocal click_point
        if event == cv2.EVENT_LBUTTONDOWN:
            click_point = [x, y]

    cv2.namedWindow("SAM3 Real-Time")
    cv2.setMouseCallback("SAM3 Real-Time", mouse_cb)

    bgr = None
    while click_point is None:
        frames = align.process(pipeline.wait_for_frames())
        color_frame = frames.get_color_frame()
        if not color_frame: continue
        
        bgr = np.asanyarray(color_frame.get_data())
        display = bgr.copy()
        cv2.putText(display, "Click on the object to segment it", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("SAM3 Real-Time", display)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            pipeline.stop()
            cv2.destroyAllWindows()
            return
            
    print(f"Clicked at {click_point}. Starting tracking...")
    
    # ── HACK: DYNAMIC FRAME INJECTION ──
    # Override get_frame to feed live images to the internal SAM vision encoder
    original_get_frame = getattr(inference_session, 'get_frame', None)
    current_live_tensor = None
    current_frame_idx = 0
    
    def custom_get_frame(idx):
        if idx == current_frame_idx and current_live_tensor is not None:
            return current_live_tensor
        if original_get_frame:
            return original_get_frame(idx)
        return current_live_tensor
        
    if hasattr(inference_session, 'get_frame'):
        inference_session.get_frame = custom_get_frame

    # ── FRAME 0 (INITIAL PROMPT) ──
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    current_live_tensor = processor.image_processor(images=Image.fromarray(rgb), return_tensors="pt")["pixel_values"][0].to(device, dtype=torch.bfloat16)
    
    if hasattr(inference_session, 'pixel_values'):
        inference_session.pixel_values[0] = current_live_tensor
        
    processor.add_inputs_to_inference_session(
        inference_session=inference_session,
        frame_idx=0,
        obj_ids=1,
        input_points=[[[click_point]]],
        input_labels=[[[1]]],
    )

    print("\n[3/3] Tracking Live! Press 'q' to stop.")
    
    with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
        # Forward pass for initial frame
        sam_outputs = model(inference_session=inference_session, frame_idx=0)
        
        # Real-time processing loop
        for frame_idx in range(1, MAX_FRAMES):
            current_frame_idx = frame_idx
            
            # Clear vision cache so it's forced to recompute features for our live injected tensor
            if hasattr(inference_session, 'cache'):
                for key in dir(inference_session.cache):
                    attr = getattr(inference_session.cache, key)
                    if isinstance(attr, dict):
                        attr.pop(frame_idx, None)
            
            frames = align.process(pipeline.wait_for_frames())
            color_frame = frames.get_color_frame()
            if not color_frame: continue
            
            bgr = np.asanyarray(color_frame.get_data())
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            
            # Inject live frame
            current_live_tensor = processor.image_processor(images=Image.fromarray(rgb), return_tensors="pt")["pixel_values"][0].to(device, dtype=torch.bfloat16)
            if hasattr(inference_session, 'pixel_values'):
                inference_session.pixel_values[frame_idx] = current_live_tensor
            
            # Track!
            t0 = time.time()
            sam_outputs = model(inference_session=inference_session, frame_idx=frame_idx)
            t1 = time.time()
            fps = 1.0 / (t1 - t0 + 1e-6)
            
            # Decode Mask
            video_res_masks = processor.post_process_masks(
                [sam_outputs["pred_masks"]],
                original_sizes=[[480, 640]],
                binarize=True
            )[0]
            
            mask_2d = video_res_masks[0].cpu().numpy().astype(bool)
            if len(mask_2d.shape) == 3: mask_2d = mask_2d[0]
            
            # Visualization
            overlay = bgr.copy()
            overlay[mask_2d] = [0, 255, 0]  # Green segmented area
            display = cv2.addWeighted(bgr, 0.6, overlay, 0.4, 0)
            
            cv2.putText(display, f"SAM3 Realtime | Frame {frame_idx}/{MAX_FRAMES} | FPS: {fps:.1f}", 
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        
            cv2.imshow("SAM3 Real-Time", display)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    pipeline.stop()
    cv2.destroyAllWindows()
    print("Tracking ended.")

if __name__ == "__main__":
    main()
