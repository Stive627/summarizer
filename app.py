from flask import Flask, request, jsonify
from transformers import pipeline
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Use a stronger summarization model (much better results)
summarizer = pipeline("summarization", model="facebook/bart-large-cnn", framework="pt")

@app.route('/summarize', methods=['POST'])
def summarize_text():
    data = request.get_json()
    text = data.get("text", "").strip()
    length = data.get("length", "medium")

    # Handle empty input gracefully
    if not text:
        return jsonify({"error": "No text provided for summarization"}), 400

    # Define length settings
    if length == "short":
        max_len, min_len = 60, 25
    elif length == "long":
        max_len, min_len = 150, 60
    else:
        max_len, min_len = 100, 40

    try:
        summary = summarizer(
            text,
            max_length=max_len,
            min_length=min_len,
            do_sample=False,
            truncation=True
        )
        result = summary[0]['summary_text']
    except Exception as e:
        result = f"Error during summarization: {str(e)}"

    return jsonify({"summary": result})

if __name__ == '__main__':
    app.run(debug=True)
