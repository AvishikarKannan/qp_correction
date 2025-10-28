# YOLOv8 Fine-tuning Guide for Question Paper Layout Detection

This guide will help you fine-tune YOLOv8 to better detect regions in your specific question paper format.

## 🚀 Quick Start (Recommended)

### Option 1: Automated Training
```bash
python train_custom_yolo.py
```
This will:
- Create a dataset from your images (1.jpg, 2.jpg)
- Generate basic annotations automatically
- Train a custom YOLOv8 model
- Test the model and show results

### Option 2: Manual Dataset Creation
```bash
python yolo_finetuning_guide.py
```
This provides more control over the annotation process.

## 📋 Step-by-Step Process

### Step 1: Prepare Your Data

1. **Collect Images**: Gather 20-100 question paper images
   - More images = better model performance
   - Include different layouts, lighting conditions
   - Ensure images are clear and readable

2. **Image Requirements**:
   - Format: JPG, PNG
   - Resolution: 640x640 to 1920x1920 pixels
   - File size: < 10MB per image

### Step 2: Create Annotations

#### Automatic Annotation (Quick Start)
```python
from yolo_finetuning_guide import YOLOFineTuner

fine_tuner = YOLOFineTuner("my_question_papers")
fine_tuner.prepare_images_for_annotation(["1.jpg", "2.jpg", "more_images.jpg"])
fine_tuner.create_annotation_template()
```

#### Manual Annotation (Better Results)

1. **Install LabelImg**:
   ```bash
   pip install labelImg
   labelImg
   ```

2. **Annotation Classes**:
   - `question_text`: Main question content
   - `answer_area`: Where students write answers
   - `multiple_choice`: A, B, C, D options
   - `question_number`: Question numbering
   - `instruction_text`: Headers, instructions
   - `diagram_area`: Figures, charts
   - `student_info`: Name, roll number fields

3. **Annotation Guidelines**:
   - Draw tight bounding boxes around content
   - Be consistent with class labels
   - Avoid overlapping boxes
   - Include answer writing spaces

### Step 3: Train the Model

#### Basic Training
```python
from ultralytics import YOLO

# Load pretrained model
model = YOLO('yolov8n.pt')

# Train on your dataset
results = model.train(
    data='path/to/dataset.yaml',
    epochs=100,
    imgsz=640,
    batch=16
)
```

#### Advanced Training Parameters
```python
results = model.train(
    data='dataset.yaml',
    epochs=200,           # More epochs for better learning
    imgsz=640,           # Image size
    batch=8,             # Batch size (adjust based on GPU memory)
    lr0=0.01,            # Initial learning rate
    patience=20,         # Early stopping patience
    augment=True,        # Data augmentation
    mixup=0.1,           # Mixup augmentation
    copy_paste=0.1,      # Copy-paste augmentation
    device=0             # GPU device (0 for first GPU, 'cpu' for CPU)
)
```

### Step 4: Evaluate and Test

```python
# Validate model
model = YOLO('runs/detect/train/weights/best.pt')
results = model.val()

# Test on new images
results = model('test_image.jpg')
results[0].save('result.jpg')
```

## 🔧 Integration with Main Pipeline

### Update Your Pipeline
```python
from exam_correction_pipeline import ExamCorrectionPipeline

# Use your custom model
pipeline = ExamCorrectionPipeline(
    yolo_model_path="runs/detect/train/weights/best.pt"
)

# Run pipeline with improved detection
results = pipeline.run_pipeline(
    image_path="exam_paper.jpg",
    model_answers_path="answers.json",
    output_dir="results"
)
```

## 📊 Performance Optimization

### 1. Dataset Quality
- **Size**: 50-200 images minimum
- **Diversity**: Different layouts, lighting, angles
- **Quality**: Clear, high-resolution images
- **Balance**: Equal representation of all classes

### 2. Training Parameters
```python
# For small datasets (< 50 images)
epochs=50, batch=4, patience=10

# For medium datasets (50-200 images)  
epochs=100, batch=8, patience=15

# For large datasets (> 200 images)
epochs=200, batch=16, patience=20
```

### 3. Model Selection
- **yolov8n.pt**: Fastest, least accurate (good for testing)
- **yolov8s.pt**: Balanced speed/accuracy
- **yolov8m.pt**: Better accuracy, slower
- **yolov8l.pt**: Best accuracy, slowest

### 4. Hardware Considerations
```python
# GPU Training (Recommended)
device=0  # Use first GPU

# CPU Training (Slower but works)
device='cpu'

# Multi-GPU Training
device=[0, 1]  # Use multiple GPUs
```

## 🐛 Troubleshooting

### Common Issues

1. **"No labels found"**
   - Check annotation file format (YOLO format required)
   - Ensure label files match image names
   - Verify dataset.yaml paths

2. **Low mAP scores**
   - Add more training data
   - Improve annotation quality
   - Increase training epochs
   - Use data augmentation

3. **Out of memory errors**
   - Reduce batch size
   - Use smaller image size (imgsz=416)
   - Use smaller model (yolov8n.pt)

4. **Poor detection on new images**
   - Add more diverse training data
   - Check for domain shift (different image quality/lighting)
   - Adjust confidence threshold

### Performance Metrics

- **mAP50**: Mean Average Precision at IoU 0.5 (aim for > 0.7)
- **mAP50-95**: Mean Average Precision at IoU 0.5-0.95 (aim for > 0.5)
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)

## 📈 Advanced Techniques

### 1. Data Augmentation
```python
# Built-in augmentations
augment=True,
mixup=0.1,
copy_paste=0.1,
mosaic=1.0,
hsv_h=0.015,
hsv_s=0.7,
hsv_v=0.4
```

### 2. Transfer Learning
```python
# Start from a model trained on similar data
model = YOLO('path/to/similar_model.pt')
model.train(data='your_data.yaml', epochs=50)
```

### 3. Ensemble Methods
```python
# Combine multiple models for better results
from ultralytics import YOLO

model1 = YOLO('model1.pt')
model2 = YOLO('model2.pt')

# Average predictions from both models
```

## 🎯 Expected Results

After fine-tuning, you should see:

- **Better Region Detection**: More accurate bounding boxes
- **Improved Classification**: Correct identification of question vs answer areas
- **Fewer False Positives**: Less noise in detection
- **Higher Confidence Scores**: More reliable predictions

### Before vs After Comparison
```python
# Test both models
original_model = YOLO('yolov8n.pt')
custom_model = YOLO('your_trained_model.pt')

# Compare results
original_results = original_model('test_image.jpg')
custom_results = custom_model('test_image.jpg')
```

## 📚 Additional Resources

- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [LabelImg Tool](https://github.com/heartexlabs/labelImg)
- [Roboflow Platform](https://roboflow.com/)
- [YOLO Format Guide](https://docs.ultralytics.com/datasets/detect/)

## 🤝 Support

If you encounter issues:
1. Check the troubleshooting section above
2. Review your dataset format and annotations
3. Try training with different parameters
4. Consider using a pre-trained model as starting point

Remember: Good annotations are more important than having many images. Quality over quantity!