from flask import Flask
from flask_cors import CORS  # Import CORS
from api import bp  # Your Blueprint

def create_app():
    app = Flask(__name__)

    # Apply CORS to the entire app
    CORS(app)  # This enables CORS for all routes globally

    app.register_blueprint(bp, url_prefix="/v1")

    return app

app = create_app()
