from flask import Flask, jsonify
from flask_cors import CORS  # CORS 모듈 임포트
import requests
import os

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})  # 모든 출처에 대해 CORS 허용

QRNG_API_URL = 'https://qrng.anu.edu.au/API/jsonI.php?length=1&type=uint64'  # 64비트 무작위 숫자를 가져옴

@app.route('/')
def hello():
    return "Hello, Render!"

@app.route('/random', methods=['GET'])
def get_random_number():
    try:
        response = requests.get(QRNG_API_URL)
        data = response.json()
        random_number = data['data'][0] % 10000000000 + 1
        return jsonify({'randomNumber': random_number})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)

@app.after_request
def after_request(response):
    response.headers.add('X-Content-Type-Options', 'nosniff')
    return response

@app.after_request
def after_request(response):
    response.headers.add('Cache-Control', 'no-store')
    return response
