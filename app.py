import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
import io
import glob
import uvicorn
import numpy as np
import torch
from datetime import datetime
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi import Request

import cv2
import base64
import tempfile
from typing import Any, Optional
from pydantic import BaseModel
from fastapi.responses import FileResponse, StreamingResponse

import config
from inference import run_inference
from models.pipeline import ASDScreeningPipeline

# Report generation
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle

def debug_log(message: str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_message = f"[{timestamp}] {message}"
    print(log_message)
    try:
        with open("app_debug.log", "a", encoding="utf-8") as f:
            f.write(log_message + "\n")
    except Exception as e:
        print(f"Failed to write to log file: {e}")

app = FastAPI(title="ASD Screening Multi-Fold Evaluator")


app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")
os.makedirs(config.UPLOAD_NPY_DIR, exist_ok=True)

DEVICE = config.DEVICE

# Preload models (V6 and V9)
models_dict = {}
model_metadata = {} # Store d_model for each model

def load_version_models(version_dir, version_prefix, d_model, n_layers=None):
    model_files = sorted(glob.glob(os.path.join(version_dir, "fold_*.pt")))
    for mf in model_files:
        name = f"{version_prefix}_{os.path.basename(mf).replace('.pt', '')}"
        try:
            checkpoint = torch.load(mf, map_location=DEVICE, weights_only=False)
            m = ASDScreeningPipeline(d_model=d_model, n_layers=n_layers).to(DEVICE)
            m.load_state_dict(checkpoint["model_state"])
            m.eval()
            models_dict[name] = m
            model_metadata[name] = {"d_model": d_model, "version": version_prefix}
            debug_log(f"Loaded {name} (dim={d_model})")
        except Exception as e:
            debug_log(f"Failed to load {mf}: {e}")

# 1. Load V6 (saved_models_6)
v6_dir = os.path.join(config.ROOT_DIR, "saved_models_6")
if os.path.exists(v6_dir):
    load_version_models(v6_dir, "V6", d_model=16, n_layers=3)

# 2. Load V9 (saved_models_9)
v9_dir = os.path.join(config.ROOT_DIR, "saved_models_9")
if os.path.exists(v9_dir):
    load_version_models(v9_dir, "V9", d_model=48, n_layers=3)

# 3. Load V10 (saved_models_v10)
v10_dir = os.path.join(config.ROOT_DIR, "saved_models_v10")
if os.path.exists(v10_dir):
    load_version_models(v10_dir, "V10", d_model=16, n_layers=2)

print(f"Loaded {len(models_dict)} total models: {list(models_dict.keys())}")

@app.get("/", response_class=HTMLResponse)
async def read_item(request: Request):
    return templates.TemplateResponse(request=request, name="index.html", context={"request": request})

@app.get("/models")
async def get_models():
    m = list(models_dict.keys())
    # Add version-specific ensembles
    if any(k.startswith("V6_") for k in models_dict.keys()): m.append("V6_ensemble")
    if any(k.startswith("V9_") for k in models_dict.keys()): m.append("V9_ensemble")
    if any(k.startswith("V10_") for k in models_dict.keys()): m.append("V10_ensemble")
    return {"models": m}

@app.post("/predict")
async def predict(file: UploadFile = File(...), model_selection: str = Form("ensemble")):
    thumb_b64 = None
    
    if file.filename.lower().endswith('.npy'):
        try:
            contents = await file.read()
            features = np.load(io.BytesIO(contents), allow_pickle=True)
            
            # ─── NORMALIZE NPY IF NEEDED ───
            from spatial_processor import SpatialSkeletonProcessor
            processor = SpatialSkeletonProcessor()
            
            # Case 1: [T, 33, 4] (includes visibility)
            if features.ndim == 3 and features.shape[1] == 33 and features.shape[2] == 4:
                debug_log(f"Normalizing .npy with visibility: {features.shape}")
                landmarks = features[:, :, :3]
                vis_mask = features[:, :, 3]
                features = processor.normalize_sequence(landmarks, vis_mask)
            # Case 2: [T, 33, 3]
            elif features.ndim == 3 and features.shape[1] == 33 and features.shape[2] == 3:
                debug_log(f"Normalizing .npy: {features.shape}")
                features = processor.normalize_sequence(features)
            # Case 3: [T, 99] (already flattened)
            elif features.ndim == 2 and features.shape[1] == 99:
                debug_log(f"Normalizing flattened .npy: {features.shape}")
                landmarks = features.reshape(-1, 33, 3)
                features = processor.normalize_sequence(landmarks)
            else:
                debug_log(f"Unknown .npy shape: {features.shape}, assuming already normalized or handling via run_inference fallback.")

            # ─── QUALITY CHECKS FOR NPY ───
            if features is None or len(features) == 0:
                raise ValueError("No landmarks were found in the .npy file.")
            if np.all(features == 0) or np.all(np.isnan(features)):
                raise ValueError(".npy file contains no valid skeleton data.")
            # Reject if the skeleton is completely frozen
            temporal_std = float(np.mean(np.std(features, axis=0)))
            if temporal_std < 0.02: # Slightly more lenient for .npy than video (0.05)
                raise ValueError(f"Skeleton in .npy is frozen (Movement Variance: {temporal_std:.4f}). This usually indicates a static frame or failed extraction.")

        except Exception as e:
            debug_log(f"Error loading/normalizing .npy: {e}")
            return {"error": f"Failed to load or normalize .npy file: {str(e)}"}
    elif file.filename.lower().endswith(('.mp4', '.avi', '.mov')):
        try:
            from spatial_processor import SpatialSkeletonProcessor
        except ImportError as e:
            debug_log(f"ImportError: {e}")
            return {"error": f"Import failed: {str(e)}"}
            
        # Save temp video with a safe name
        safe_filename = "".join([c if c.isalnum() else "_" for c in file.filename])
        temp_video_path = os.path.abspath(f"temp_predict_{safe_filename}.mp4")
        debug_log(f"Saving video to {temp_video_path}")
        with open(temp_video_path, "wb") as f:
            f.write(await file.read())
            
        # Extract thumbnail
        debug_log(f"Extracting thumbnail from {temp_video_path}")
        thumb_path = extract_thumbnail(temp_video_path)
        if thumb_path:
            with open(thumb_path, "rb") as f:
                thumb_data = f.read()
                thumb_b64 = "data:image/jpeg;base64," + base64.b64encode(thumb_data).decode('utf-8')
            debug_log(f"Thumbnail encoded, size: {len(thumb_b64)}")
            try: os.remove(thumb_path)
            except: pass
        else:
            debug_log("Thumbnail extraction FAILED (extract_thumbnail returned None)")

        try:
            processor = SpatialSkeletonProcessor()
            features = processor.process_video(temp_video_path)
            debug_log(f"Features extracted, shape: {features.shape if features is not None else 'None'}")
            
            # Reject if empty, None, or entirely zero/NaN
            if features is None or len(features) == 0:
                raise ValueError("No landmarks were extracted.")
            if np.all(features == 0) or np.all(np.isnan(features)):
                raise ValueError("Video is entirely unclear. MediaPipe could not detect a valid person/skeleton in any frame.")
            # Reject if the skeleton is completely frozen
            temporal_std = float(np.mean(np.std(features, axis=0)))
            if temporal_std < 0.05:
                raise ValueError(f"Skeleton is completely frozen (Movement Variance: {temporal_std:.4f}). MediaPipe could not detect fluid human movement in this incredibly short or static video.")

            # ─── AUTO-SAVE NPY (from now on) ───
            try:
                npy_filename = f"{safe_filename}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.npy"
                save_path = os.path.join(config.UPLOAD_NPY_DIR, npy_filename)
                np.save(save_path, features)
                debug_log(f"Auto-saved features to {save_path}")
            except Exception as save_err:
                debug_log(f"Failed to auto-save .npy: {save_err}")

        except Exception as e:
            try:
                os.remove(temp_video_path)
            except:
                pass
            debug_log(f"Error processing video: {e}")
            return {"error": str(e)}
    else:
        return {"error": "Please upload a valid .npy or video file (.mp4, .avi, .mov)."}
    
    if "ensemble" in model_selection:
        if "V6" in model_selection:
            target_version = "V6"
        elif "V10" in model_selection:
            target_version = "V10"
        else:
            target_version = "V9"
        selected_models = {k: v for k, v in models_dict.items() if k.startswith(target_version)}
        
        if not selected_models:
            return {"error": f"No models found for {target_version} ensemble"}
            
        all_probs = []
        all_clip_probs = []
        all_temporal = []
        models_list = list(selected_models.values())
            
        # ─── LOG FEATURE STATS ───
        feat_mean = float(np.mean(features))
        feat_std = float(np.std(features))
        feat_max = float(np.max(features))
        feat_min = float(np.min(features))
        debug_log(f"Inference Features - Mean: {feat_mean:.4f}, Std: {feat_std:.4f}, Max: {feat_max:.4f}, Min: {feat_min:.4f}")

        for name, model in selected_models.items():
            prob, clip_probs, _, fold_details = run_inference(features, model, DEVICE)
            all_probs.append(prob)
            all_clip_probs.extend(clip_probs)
            all_temporal.append(fold_details.get("temporal_data", []))
            debug_log(f"Fold {name} -> P(ASD): {prob:.4f}")
            
        final_prob = float(np.mean(all_probs))
        debug_log(f"Ensemble Final Prob: {final_prob:.4f}")
        # ─── UNIFIED CLASSIFICATION (USES CONFIG 0.50 THRESHOLD) ───
        risk_level, confidence, details = ASDScreeningPipeline.classify_risk(
            final_prob, all_clip_probs,
            tau_low=config.TAU_LOW, tau_high=config.TAU_HIGH, 
            abstain_conf=config.ABSTAIN_CONFIDENCE, 
            consistency_std=config.CONSISTENCY_STD_THRESH
        )

        details["thumbnail"] = thumb_b64
        
        # Aggregate temporal data by averaging probabilities at each frame
        if all_temporal:
            n_models = len(models_list)
            first_fold = all_temporal[0]
            agg_temporal = []
            for i in range(len(first_fold)):
                clip_sum_prob = sum(fold[i]["prob"] for fold in all_temporal)
                agg_temporal.append({
                    "start_frame": first_fold[i]["start_frame"],
                    "end_frame": first_fold[i]["end_frame"],
                    "prob": clip_sum_prob / n_models,
                    "signatures": first_fold[i]["signatures"] 
                })
            details["temporal_data"] = agg_temporal

        details["n_clips"] = len(all_clip_probs) // len(models_list)
        details["model_agreement_std"] = float(np.std(all_probs))
        # Frame-level energy is identical across folds (same raw features)
        # Grab from first fold's already-computed details
        first_fold_details = run_inference(features, models_list[0], DEVICE)[3]
        if "frame_energies" in first_fold_details:
            details["frame_energies"] = first_fold_details["frame_energies"]
        
        # Copy explainability biomarkers and attention curves from first fold details
        for key in ["asymmetry", "jerkiness", "cadence_instability", "attention_peaks", "global_attention", "total_frames"]:
            if key in first_fold_details:
                details[key] = first_fold_details[key]
    else:
        if model_selection not in models_dict:
            return {"error": "Invalid model selection"}
        model = models_dict[model_selection]
        final_prob, clip_probs, risk_level, details = run_inference(features, model, DEVICE)
        
        # ─── UNIFIED CLASSIFICATION (USES CONFIG 0.50 THRESHOLD) ───
        risk_level, confidence, details = ASDScreeningPipeline.classify_risk(
            final_prob, clip_probs,
            tau_low=config.TAU_LOW, tau_high=config.TAU_HIGH, 
            abstain_conf=config.ABSTAIN_CONFIDENCE, 
            consistency_std=config.CONSISTENCY_STD_THRESH
        )
        
        details["thumbnail"] = thumb_b64
        
    return {
        "final_prob": final_prob,
        "risk_level": risk_level,
        "details": details,
        "thumbnail": thumb_b64
    }

@app.get("/predict_v6_fold3")
async def predict_v6_fold3_get():
    return {"message": "This is a POST endpoint. Please upload an .npy file via API or use the main website dropdown (Fold 3)."}

@app.post("/predict_v6_fold3")
async def predict_v6_fold3(file: UploadFile = File(...)):
    """Dedicated endpoint for the Truth-Tested Fold 3 model only."""
    # 1. Load data
    contents = await file.read()
    try:
        if file.filename.lower().endswith('.npy'):
            data = np.load(io.BytesIO(contents))
            if data.ndim == 3: data = data.reshape(data.shape[0], -1)
        else:
            # For video, we'd need to extract landmarks (using existing logic)
            # To keep this fast, we'll assume .npy or use a helper
            return {"error": "Fold 3 dedicated endpoint currently supports .npy only for speed."}
            
        # 2. Normalize
        mean = data.mean(axis=0)
        std = data.std(axis=0) + 1e-6
        data = (data - mean) / std
        data_torch = torch.from_numpy(data).float().to(DEVICE).unsqueeze(0)
        
        # 3. Predict using Fold 3 specifically
        target_model = "V6_fold_3"
        if target_model not in models_dict:
            return {"error": f"{target_model} not found in models_dict. Loaded: {list(models_dict.keys())}"}
            
        model = models_dict[target_model]
        prob, clip_probs, risk_level, details = run_inference(data_torch, model, DEVICE)
        
        return {
            "model": "v4_fold3",
            "final_prob": prob,
            "label": "Atypical" if prob >= 0.5 else "Typical",
            "risk_level": risk_level,
            "details": details
        }
    except Exception as e:
        return {"error": str(e)}

class ReportData(BaseModel):
    filename: str
    risk_level: str
    final_prob: float
    confidence: float
    model_agreement: float
    chart_image: str  # Base64 string
    thumbnail_image: Optional[str] = None  # Base64 string
    n_clips: int
    rapid_motion_detected: bool
    enable_abstain: bool = True
    asymmetry: Optional[float] = 0.25
    jerkiness: Optional[float] = 0.003
    cadence_instability: Optional[float] = 0.007
    attention_peaks: Optional[list] = []

def extract_thumbnail(video_path):
    """Saves a representative frame to a temp file for the report."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
        
    success, frame = cap.read()
    # Skip some frames to get a more representative image (around 1 second in)
    for _ in range(30):
        s, f = cap.read()
        if s:
            success, frame = s, f
        else:
            break
    
    if success:
        thumb_fd, thumb_path = tempfile.mkstemp(suffix=".jpg")
        os.close(thumb_fd) 
        cv2.imwrite(thumb_path, frame)
        cap.release()
        return thumb_path
    
    cap.release()
    return None

@app.post("/generate-report")
async def generate_report(data: ReportData):
    """Generates a professional clinical PDF report."""
    
    # BACKEND ENFORCEMENT: If abstain/recheck is disabled, ensure we use ASD/TD
    risk_text = data.risk_level
    if not data.enable_abstain:
        if any(x in risk_text.upper() for x in ["ABSTAIN", "RECHECK"]):
            risk_text = "ASD" if data.final_prob >= config.DECISION_THRESHOLD else "TD"
            debug_log(f"Backend Overrode Risk (Abstain Disabled): {data.risk_level} -> {risk_text}")

    fd, path = tempfile.mkstemp(suffix=".pdf")
    doc = SimpleDocTemplate(path, pagesize=letter)
    elements = []
    styles = getSampleStyleSheet()
    
    # Title
    title_style = ParagraphStyle(
        'MainTitle',
        parent=styles['Heading1'],
        fontSize=24,
        spaceAfter=30,
        textColor=colors.HexColor("#2563eb")
    )
    elements.append(Paragraph("ASD Screening Diagnostic Report", title_style))
    elements.append(Paragraph(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
    elements.append(Spacer(1, 20))
    
    # Decode chart image
    try:
        header, encoded = data.chart_image.split(",", 1)
        chart_data = base64.b64decode(encoded)
        chart_temp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        chart_temp.write(chart_data)
        chart_temp.close()
        chart_temp_name = chart_temp.name
    except Exception as e:
        print(f"Error decoding chart: {e}")
        chart_temp_name = None
    
    # Header Section with Thumbnail
    thumb_temp_name = None
    if data.thumbnail_image:
        try:
            h_thumb, e_thumb = data.thumbnail_image.split(",", 1)
            thumb_data = base64.b64decode(e_thumb)
            thumb_temp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
            thumb_temp.write(thumb_data)
            thumb_temp.close()
            thumb_temp_name = thumb_temp.name
            
            # Determine color and display text
            # Map colors: ASD/High -> Red, TD/Low -> Green, others -> Amber
            risk_upper = risk_text.upper()
            if "ASD" in risk_upper or "HIGH" in risk_upper:
                risk_color = "red"
            elif "TD" in risk_upper or "LOW" in risk_upper:
                risk_color = "green"
            else:
                risk_color = "#f59e0b"  # Amber for ABSTAIN / RECHECK

            # Create a table for header info + thumbnail
            header_table_data = [[
                [
                    Paragraph("<b>Session Summary</b>", styles['Heading2']),
                    Paragraph(f"<b>Source File:</b> {data.filename}", styles['Normal']),
                    Paragraph(f"<b>Risk Classification:</b> <font color='{risk_color}'>{risk_text}</font>", styles['Normal']),
                    Paragraph(f"<b>ASD Probability:</b> {data.final_prob:.2%}", styles['Normal']),
                ],
                Image(thumb_temp_name, width=160, height=120)
            ]]
            header_table = Table(header_table_data, colWidths=[310, 190])
            header_table.setStyle(TableStyle([('VALIGN', (0, 0), (-1, -1), 'TOP')]))
            elements.append(header_table)
        except Exception as e:
            print(f"Error processing thumbnail: {e}")
            risk_text = data.risk_level
            risk_upper = risk_text.upper()
            risk_color = "red" if ("ASD" in risk_upper or "HIGH" in risk_upper) else "green"
            if "ABSTAIN" in risk_upper or "RECHECK" in risk_upper: risk_color = "#f59e0b"

            elements.append(Paragraph("<b>Session Summary</b>", styles['Heading2']))
            elements.append(Paragraph(f"<b>Source File:</b> {data.filename}", styles['Normal']))
            elements.append(Paragraph(f"<b>Risk Classification:</b> <font color='{risk_color}'>{risk_text}</font>", styles['Normal']))
            elements.append(Paragraph(f"<b>ASD Probability:</b> {data.final_prob:.2%}", styles['Normal']))
    else:
        # Determine color for non-thumbnail case too
        risk_text = data.risk_level
        risk_upper = risk_text.upper()
        if "ASD" in risk_upper or "HIGH" in risk_upper:
            risk_color = "red"
        elif "TD" in risk_upper or "LOW" in risk_upper:
            risk_color = "green"
        else:
            risk_color = "#f59e0b"

        elements.append(Paragraph("<b>Session Summary</b>", styles['Heading2']))
        elements.append(Paragraph(f"<b>Source File:</b> {data.filename}", styles['Normal']))
        elements.append(Paragraph(f"<b>Risk Classification:</b> <font color='{risk_color}'>{risk_text}</font>", styles['Normal']))
        elements.append(Paragraph(f"<b>ASD Probability:</b> {data.final_prob:.2%}", styles['Normal']))

    elements.append(Spacer(1, 20))
    
    # Results Table
    results_data = [
        ["Metric", "Value", "Notes"],
        ["Confidence Level", f"{data.confidence:.1%}", "Statistical certainty of the model"],
        ["Model Agreement", f"{data.model_agreement:.1%}", "Consensus between ensemble folds"],
        ["Observation Period", f"{data.n_clips} segments", "Number of 3-second clips analyzed"],
        ["Rapid Motion", "YES" if data.rapid_motion_detected else "NO", "Significant hyperactivity detected"]
    ]
    t = Table(results_data, colWidths=[150, 100, 200])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.HexColor("#475569")),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
    ]))
    elements.append(t)
    elements.append(Spacer(1, 15))

    # Biomechanical Gait Biomarkers Table
    elements.append(Paragraph("<b>Biomechanical Gait Biomarkers</b>", styles['Heading2']))
    biomarkers_data = [
        ["Gait Biomarker", "Patient Value", "Typical Baseline", "Clinical Indication"],
        ["Bilateral Gait Asymmetry", f"{data.asymmetry:.4f}", "0.2384", "Atypical bilateral swing coordination" if data.asymmetry > 0.255 else "Normal coordination balance"],
        ["Cadence Rhythm Instability", f"{data.cadence_instability:.4f}", "0.0194", "Atypical temporal gait periodicity" if data.cadence_instability > 0.023 else "Healthy stride periodicity"],
        ["Joint Jerkiness Index", f"{data.jerkiness:.4f}", "0.0128", "Atypical jerk scale" if data.jerkiness > 0.020 else "Smooth trajectory speed"]
    ]
    bio_table = Table(biomarkers_data, colWidths=[150, 90, 100, 160])
    bio_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
    ]))
    elements.append(bio_table)
    elements.append(Spacer(1, 15))

    # Temporal Attention Peaks section
    elements.append(Paragraph("<b>Temporal Attention Attribution & Gait Cycle Phases</b>", styles['Heading2']))
    if data.attention_peaks:
        elements.append(Paragraph("The model's temporal attention layer isolated the following highly salient movement segments:", styles['Normal']))
        for i, peak in enumerate(data.attention_peaks):
            p_text = f"• <b>Peak Phase {i+1}:</b> Frames {peak['start_frame']} - {peak['end_frame']} (approx. {(peak['start_frame']/30.0):.1f}s - {(peak['end_frame']/30.0):.1f}s). Dominant movement region: <b>{peak['dominant_group'].upper()}</b>. Attention attribution weight: <b>{peak['weight']:.1%}</b>."
            elements.append(Paragraph(p_text, styles['Normal']))
    else:
        elements.append(Paragraph("<i>No significant temporal attention spikes detected. Gait pattern is uniformly structured.</i>", styles['Normal']))
    
    elements.append(Spacer(1, 15))
    
    # Motion Analytics Chart
    elements.append(Paragraph("<b>Temporal Motion Analytics</b>", styles['Heading2']))
    if chart_temp_name:
        img = Image(chart_temp_name, width=500, height=250)
        elements.append(img)
    else:
        elements.append(Paragraph("<i>Chart could not be generated</i>", styles['Normal']))
    elements.append(Paragraph("<font size=8 color='grey'>The graph represents per-frame motion energy across body groups (Head, Arms, Legs).</font>", styles['Normal']))
    elements.append(Spacer(1, 20))
    
    # Footer
    elements.append(Paragraph("<b>Disclaimer:</b> This report is generated by an AI screening tool and is intended for clinical assistance only. A formal diagnosis should only be made by a qualified healthcare professional.", ParagraphStyle('Disclaimer', fontName='Helvetica-Oblique', fontSize=8, textColor=colors.grey)))
    
    doc.build(elements)
    
    # Cleanup temp images
    for tmp_file in [chart_temp_name, thumb_temp_name]:
        if tmp_file:
            try: os.unlink(tmp_file)
            except: pass
    
    return FileResponse(path, filename=f"ASD_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf", media_type='application/pdf')

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
