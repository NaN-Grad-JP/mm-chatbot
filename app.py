from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from bot import answer

app = Flask(__name__)
CORS(app)

@app.route("/")
def home():
    return send_from_directory(".", "chat.html")

@app.route("/chat", methods=["POST"])
def chat():
    message = (request.json or {}).get("message", "").strip()
    if not message:
        return jsonify({"reply": "Please type a question."})
    if len(message) > 500:
        return jsonify({"reply": "Question is too long. Please shorten it."})
    try:
        return jsonify({"reply": answer(message)})
    except Exception as e:
        print("Error:", e)
        return jsonify({"reply": "Sorry, something went wrong. Please try again."})

if __name__ == "__main__":
    app.run(port=5000)
