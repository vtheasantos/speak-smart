from fpdf import FPDF
import datetime
import os

def classify_rating(rate, ratio):
    if 35 <= ratio <= 60:
        return "Excellent", "Your active gesture ratio falls within the range observed in effective public speakers."
    elif 25 <= ratio < 35 or 60 < ratio <= 75:
        return "Satisfactory", "Your gesture behavior is reasonably balanced but slightly outside the typical range of effective speakers."
    elif ratio < 25:
        return "Needs Improvement", "Your active ratio is low, suggesting minimal hand gesturing."
    else:
        return "Needs Improvement", "Your active ratio is very high, suggesting constant or excessive gesturing."

def generate_report(gesture_rate, active_ratio, avg_gesture_duration_sec=0, session_duration_sec=0, output_path=None, label=None):
    """
    label: optional short tag (e.g. "absent_test", "ted_cuddy") to make the
    filename identifiable instead of a bare timestamp.
    """
    rating, explanation = classify_rating(gesture_rate, active_ratio)

    if output_path is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        tag = f"_{label}" if label else ""
        output_path = f"reports/session_report{tag}_{timestamp}.pdf"

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "SpeakSmart Session Report", ln=True, align="C")

    pdf.set_font("Helvetica", "", 11)
    pdf.ln(10)
    pdf.cell(0, 8, f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True)
    pdf.ln(5)

    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "Metrics", ln=True)
    pdf.set_font("Helvetica", "", 11)
    duration_text = (
        f"{session_duration_sec:.1f} sec"
        if session_duration_sec < 60
        else f"{session_duration_sec / 60:.1f} min"
    )
    pdf.cell(0, 8, f"Session Duration: {duration_text}", ln=True)
    pdf.cell(0, 8, f"Gesture Rate: {gesture_rate:.1f} gestures/min", ln=True)
    pdf.cell(0, 8, f"Active Ratio: {active_ratio:.1f}%", ln=True)
    pdf.cell(0, 8, f"Avg. Gesture Duration: {avg_gesture_duration_sec:.1f}s", ln=True)

    pdf.ln(5)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "Overall Rating", ln=True)
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, rating, ln=True)

    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(0, 6, explanation)

    pdf.ln(5)
    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(0, 6,
        "Benchmark based on research findings: moderate-intensity gesturing is "
        "associated with higher speaker effectiveness than excessive or minimal "
        "gesturing (Rodero, 2022)."
    )

    os.makedirs("reports", exist_ok=True)
    pdf.output(output_path)
    print(f"Report saved to {output_path}")


if __name__ == "__main__":
    generate_report(gesture_rate=15.0, active_ratio=55.0, avg_gesture_duration_sec=3.2, session_duration_sec=300)