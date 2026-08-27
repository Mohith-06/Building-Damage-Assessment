import os
import sys
import glob
import traceback
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

sys.path.append(os.path.dirname(__file__))
from inference_pipeline import run_inference
from generate_report import generate_pdf
from temporal_pipeline import run_temporal
from generate_temporal_report import generate_temporal_pdf

app = Flask(__name__)
CORS(app)

OUTPUT_ROOT = r"D:\Building-Damage-Assessment-2\outputs"

@app.route("/api/damage", methods=["POST"])
def damage_analysis():
    try:
        data = request.json
        pre_path, post_path = data["pre_path"], data["post_path"]
        out_dir = os.path.join(OUTPUT_ROOT, "web_damage")
        summary = run_inference(pre_path, post_path, out_dir)

        generate_pdf(
            os.path.join(out_dir, "results.json"),
            os.path.join(out_dir, "annotated_result.png"),
            os.path.join(out_dir, "gradcam"),
            os.path.join(out_dir, "damage_report.pdf"),
            disaster_name=os.path.basename(pre_path)
        )
        return jsonify({
            "success": True,
            "summary": summary["counts"],
            "total_buildings": summary["total_buildings"],
            "annotated_image": "/api/file?path=" + os.path.join(out_dir, "annotated_result.png"),
            "pdf_path": os.path.join(out_dir, "damage_report.pdf")
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/temporal", methods=["POST"])
def temporal_analysis():
    try:
        data = request.json
        pre_path, post_folder = data["pre_path"], data["post_folder"]
        image_files = sorted(
            glob.glob(os.path.join(post_folder, "*.png")) +
            glob.glob(os.path.join(post_folder, "*.jpg")) +
            glob.glob(os.path.join(post_folder, "*.jpeg"))
        )
        if not image_files:
            return jsonify({"success": False, "error": "No images found in that folder"}), 400

        post_entries = [(f"day{i+1}", path) for i, path in enumerate(image_files)]
        out_dir = os.path.join(OUTPUT_ROOT, "web_temporal")
        buildings_timeline = run_temporal(pre_path, post_entries, out_dir)

        generate_temporal_pdf(
            os.path.join(out_dir, "temporal_results.json"),
            os.path.join(out_dir, "severity_trend.png"),
            os.path.join(out_dir, "temporal_report.pdf"),
            disaster_name=os.path.basename(pre_path)
        )

        trend_counts = {}
        for b in buildings_timeline:
            trend_counts[b["trend"]] = trend_counts.get(b["trend"], 0) + 1

        return jsonify({
            "success": True,
            "days": [label for label, _ in post_entries],
            "total_buildings": len(buildings_timeline),
            "trend_counts": trend_counts,
            "chart_image": "/api/file?path=" + os.path.join(out_dir, "severity_trend.png"),
            "pdf_path": os.path.join(out_dir, "temporal_report.pdf")
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/file")
def serve_file():
    path = request.args.get("path")
    if not path or not os.path.exists(path):
        return "Not found", 404
    return send_file(path)


@app.route("/api/open_pdf")
def open_pdf():
    path = request.args.get("path")
    if path and os.path.exists(path):
        os.startfile(path)
        return jsonify({"opened": True})
    return jsonify({"opened": False}), 404


if __name__ == "__main__":
    app.run(port=5050, debug=True)