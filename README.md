# Dog Breed Classifier

This project is a deep learning-based dog breed classifier built using TensorFlow, Keras, and Streamlit. It leverages transfer learning with MobileNetV2 and the Stanford Dogs dataset to identify 120 different dog breeds from images.

## Technical Highlights

- **Dataset:** Uses the Stanford Dogs dataset via TensorFlow Datasets.
- **Preprocessing:** Images are resized to 224x224 and normalized for efficient training and inference.
- **Model Architecture:**
  - Transfer learning with MobileNetV2 (pre-trained on ImageNet).
  - Added global average pooling and a dense softmax layer for classification.
- **Training:**
  - Model trained for multiple epochs with Adam optimizer and sparse categorical cross-entropy loss.
  - Training and validation accuracy plotted using Matplotlib.
- **Prediction:**
  - Standalone script (`predict.py`) for command-line predictions.
  - Streamlit app (`dog_classifier_app.py`) for interactive demo.
- **Deployment:**
  - Model saved in the recommended Keras format (`stanford_dog_model.keras`).

## How to Run the Streamlit Demo

1. **Install Requirements**

   Ensure you have Python 3.8+ installed. Then install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. **Download/Train the Model**

   If you don't have `stanford_dog_model.keras`, run the training script:

   ```bash
   python train_model.py
   ```

   This will download the dataset, train the model, and save it.

3. **Run the Streamlit App**

   ```bash
   streamlit run dog_classifier_app.py
   ```

   - Upload a dog image (JPG, JPEG, PNG).
   - The app will display the image, predicted breed, and confidence.

## Files

- `train_model.py`: Model training script.
- `predict.py`: Command-line prediction script.
- `dog_classifier_app.py`: Streamlit demo app.
- `stanford_dog_model.keras`: Saved model file.
- `requirements.txt`: Python dependencies.

## Example Usage

**Command-line prediction:**

```bash
python predict.py path_to_dog_image.jpg
```

**Streamlit demo:**

```bash
streamlit run dog_classifier_app.py
```

---