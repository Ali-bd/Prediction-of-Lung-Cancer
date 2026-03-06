import joblib
import numpy as np
from flask import Flask, request, render_template, send_file
from fpdf import FPDF
from io import BytesIO

app = Flask(__name__)

# --- Load Model Pipeline ---
# This single .pkl file contains the scaler AND the model.
try:
    pipeline = joblib.load("models/model_pipeline.pkl")
    print("Model pipeline loaded successfully.")
except FileNotFoundError:
    print("Error: model_pipeline.pkl not found.")
    print("Please run train_pipeline.py first.")
    pipeline = None

# Define gene names (must match training)
GENE_NAMES = ["AHNAK", "S100A4", "ANXA2", "TBX5", "CDKN2A", "CTNNB1", "TP53"]
LABELS = ["Normal", "Lung Cancer"] # 0 = Normal, 1 = Lung Cancer

# --- Routes ---

@app.route('/')
def home():
    """Render the home page."""
    return render_template('index.html')

@app.route('/predict_page')
def predict_page():
    """Render the page with the input form."""
    return render_template('result.html', genes=GENE_NAMES)

@app.route('/predict', methods=['POST'])
def predict():
    """Handle the prediction request."""
    if pipeline is None:
        return render_template('result.html', genes=GENE_NAMES, error="Model not loaded.")

    try:
        # 1. Get raw inputs from the form
        raw_inputs = []
        form_inputs = {}
        for gene in GENE_NAMES:
            val = float(request.form[gene])
            raw_inputs.append(val)
            form_inputs[gene] = val
        
        # 2. Convert to numpy array
        # We use the raw, unscaled inputs directly
        model_input = np.array(raw_inputs).reshape(1, -1)

        # 3. Predict using the pipeline
        # The pipeline handles internal scaling
        pred_class_idx = pipeline.predict(model_input)[0]
        pred_proba = pipeline.predict_proba(model_input)[0]

        prediction_label = LABELS[int(pred_class_idx)]
        confidence = pred_proba[int(pred_class_idx)] * 100

        result = {
            "label": prediction_label,
            "confidence": f"{confidence:.2f}%"
        }

        # Render the same page with results
        return render_template(
            'result.html',
            genes=GENE_NAMES,
            form_inputs=form_inputs,
            prediction=result,
        )
    # THIS BLOCK WAS MISSING
    except Exception as e:
        print(f"Error during prediction: {e}")
        return render_template('result.html', genes=GENE_NAMES, error=f"Error: Please check all inputs. {e}")

# ... @app.route('/') ...  <-- REMOVING THIS LINE
# ... @app.route('/predict_page') ...  <-- REMOVING THIS LINE
# ... @app.route('/predict', methods=['POST']) ...  <-- REMOVING THIS LINE

@app.route('/download_pdf', methods=['POST'])
def download_pdf():
    """Generate and send a PDF report."""
    try:
        # Get data from the hidden form fields
        prediction_label = request.form.get('prediction_label')
        inputs = {}
        for gene in GENE_NAMES:
            inputs[gene] = request.form.get(gene)

        # Create PDF
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font('Arial', 'B', 16)
        
        pdf.cell(0, 10, 'Lung Cancer Prediction Report', ln=True, align='C')
        pdf.ln(10) # Add a break
        
        # --- Input Values Table ---
        pdf.set_font('Arial', 'B', 12)
        pdf.cell(95, 10, 'Gene', border=1, align='C')
        pdf.cell(95, 10, 'Value', border=1, ln=True, align='C')
        
        pdf.set_font('Arial', '', 12)
        for gene in GENE_NAMES:
            pdf.cell(95, 8, f"  {gene}", border=1)
            pdf.cell(95, 8, f"  {inputs.get(gene, 'N/A')}", border=1, ln=True)
        
        pdf.ln(10)
        
        # --- Prediction Result ---
        pdf.set_font('Arial', '', 14)
        pdf.write(5, 'Prediction: ')
        pdf.set_font('Arial', 'B', 14)
        pdf.write(5, f"{prediction_label}")

        # Send the PDF
        # FIX: pdf.output(dest='S') already returns a bytes object.
        # Do not call .encode('latin-1') on it.
        pdf_bytes = pdf.output(dest='S')
        
        return send_file(
            BytesIO(pdf_bytes),
            mimetype='application/pdf',
            as_attachment=True,
            download_name='lung_cancer_report.pdf'
        )
        
    except Exception as e:
        print(f"Error creating PDF: {e}")
        return "Error creating PDF", 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0')