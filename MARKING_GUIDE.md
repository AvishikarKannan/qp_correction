# How to Mark Your Images for Training

## 📋 Quick Steps

1. **Open your images** (1.jpg, 2.jpg) in any image editor
2. **Draw green bounding boxes** around each question region you want to detect
3. **Save as** `1_marked.jpg` and `2_marked.jpg`
4. **Run the extraction script**

## 🎨 Marking Guidelines

### What to Mark
✅ **DO mark these regions:**
- Complete question text areas
- Question numbers with their content
- Answer writing spaces
- Multiple choice options (if you want them detected)
- Diagram areas that belong to questions

❌ **DON'T mark these:**
- Roll number fields
- Student name areas
- Page headers/footers
- Empty spaces
- Instructions that aren't questions

### How to Draw Boxes

#### Method 1: Using Paint (Windows)
1. Open image in Paint
2. Select **Rectangle** tool
3. Set outline color to **bright green** (RGB: 0, 255, 0)
4. Set fill to **No fill** (transparent)
5. Draw rectangles around question regions
6. Save as `1_marked.jpg`

#### Method 2: Using GIMP (Free)
1. Open image in GIMP
2. Select **Rectangle Select** tool
3. Draw rectangle around region
4. Go to **Edit → Stroke Selection**
5. Set color to bright green, width 3-5px
6. Repeat for all regions
7. Export as `1_marked.jpg`

#### Method 3: Using Online Tools
- Use **Photopea** (free online Photoshop): photopea.com
- Use **Canva** or similar tools

### Box Drawing Tips

1. **Tight but complete**: Draw boxes that include all text but minimize empty space
2. **Don't overlap**: Avoid overlapping boxes
3. **Consistent color**: Use the same shade of green for all boxes
4. **Clear visibility**: Make sure boxes are clearly visible (3-5px thick lines)

## 🎯 Example Marking Strategy

For a typical question paper:

```
┌─────────────────────────────────────┐
│ [Header - DON'T mark]               │
├─────────────────────────────────────┤
│ ┌─────────────────────────────────┐ │ ← Mark this: Question 1 + options
│ │ 1. What is the capital of...    │ │
│ │ A) Paris  B) London  C) Rome    │ │
│ └─────────────────────────────────┘ │
│                                     │
│ ┌─────────────────────────────────┐ │ ← Mark this: Question 2
│ │ 2. Calculate the area of...     │ │
│ │ [Answer space]                  │ │
│ └─────────────────────────────────┘ │
│                                     │
│ Roll No: _____ [DON'T mark]         │
└─────────────────────────────────────┘
```

## 🔧 File Naming

- Original: `1.jpg` → Marked: `1_marked.jpg`
- Original: `2.jpg` → Marked: `2_marked.jpg`

## ✅ Quality Check

Before running the extraction:

1. **Green color**: Boxes should be bright green (easily detectable)
2. **Complete coverage**: Each box covers the entire question region
3. **No noise**: Only question regions are marked
4. **Clear boundaries**: Box edges are clean and visible
5. **Proper format**: Files saved as `*_marked.jpg`

## 🚀 After Marking

Once you have your marked images:

```bash
# Run the extraction and training
python extract_annotations_from_marked_images.py
```

The script will:
1. ✅ Extract green boxes automatically
2. ✅ Convert to YOLO training format
3. ✅ Train a custom model
4. ✅ Test on your original images
5. ✅ Show you the results

## 🎯 Expected Results

With properly marked images, you should get:
- **High accuracy**: 80-95% detection rate
- **Clean detection**: No more roll numbers or empty spaces
- **Complete coverage**: All actual questions detected
- **Ready for production**: Model works with your specific layout

## 💡 Pro Tips

1. **Be consistent**: Mark similar regions the same way across images
2. **Include context**: Include some surrounding space in boxes
3. **Test iteratively**: Start with 2 images, see results, then add more
4. **Quality over quantity**: 2 well-marked images beat 10 poorly marked ones

---

**Ready to mark your images? The extraction script is waiting for your `*_marked.jpg` files!** 🎨