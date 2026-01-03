from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image
import numpy as np
import io

app = Flask(__name__)

# Load model
model = load_model('model_cnn_cat_dog.h5')

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'Tidak ada file diupload'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Nama file kosong'})

    try:
        # Preprocessing
        image = Image.open(file)
        
        # Konversi ke RGB
        if image.mode != "RGB":
            image = image.convert("RGB")
            
        image = image.resize((64, 64))
        image = img_to_array(image)
        image = image / 255.0
        image = np.expand_dims(image, axis=0)

        # Prediksi
        hasil = model.predict(image)
        probability = float(hasil[0][0]) # Konversi ke float biasa biar bisa di JSON

        if probability > 0.5:
            label = "ANJING 🐶"
            confidence = f"{probability*100:.2f}%"
        else:
            label = "KUCING 🐱"
            confidence = f"{(1-probability)*100:.2f}%"

        # Return hasil sebagai JSON
        return jsonify({
            'label': label,
            'confidence': confidence,
            'success': True
        })

    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)