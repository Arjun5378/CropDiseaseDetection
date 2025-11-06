from flask import Flask, render_template, request, jsonify, send_file
import os
import uuid
import base64
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont
import random

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create upload directory if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Mock disease database based on the image
DISEASE_DATABASE = {
    'Pepper': {
        'Bacterial_spot': {
            'name': 'Bacterial Spot',
            'symptoms': 'Small, dark, water-soaked spots on leaves that may have yellow halos',
            'treatment': 'Copper-based sprays, remove infected plants, practice crop rotation',
            'severity': 'High',
            'prevention': 'Use disease-free seeds, avoid overhead watering'
        },
        'healthy': {
            'name': 'Healthy Pepper',
            'symptoms': 'No signs of disease',
            'treatment': 'Maintain proper care routine',
            'severity': 'None',
            'prevention': 'Regular monitoring, proper spacing'
        }
    },
    'Potato': {
        'Early_blight': {
            'name': 'Early Blight',
            'symptoms': 'Dark spots with concentric rings on lower leaves',
            'treatment': 'Fungicide applications, proper sanitation',
            'severity': 'Medium',
            'prevention': 'Crop rotation, resistant varieties'
        },
        'Late_blight': {
            'name': 'Late Blight',
            'symptoms': 'Water-soaked spots that turn brown and papery',
            'treatment': 'Systemic fungicides, remove infected plants',
            'severity': 'High',
            'prevention': 'Proper spacing, avoid overhead irrigation'
        },
        'healthy': {
            'name': 'Healthy Potato',
            'symptoms': 'No signs of disease',
            'treatment': 'Regular maintenance',
            'severity': 'None',
            'prevention': 'Good soil drainage'
        }
    },
    'Tomato': {
        'Target_Spot': {
            'name': 'Target Spot',
            'symptoms': 'Brown spots with concentric rings and yellow halos',
            'treatment': 'Fungicide sprays, improve air circulation',
            'severity': 'Medium',
            'prevention': 'Proper spacing, remove plant debris'
        },
        'Tomato_mosaic_virus': {
            'name': 'Tomato Mosaic Virus',
            'symptoms': 'Mottled light and dark green patterns on leaves',
            'treatment': 'No cure, remove infected plants',
            'severity': 'High',
            'prevention': 'Use virus-free seeds, sanitize tools'
        },
        'Tomato_XellowLeaf_Curl_Virus': {
            'name': 'Tomato Yellow Leaf Curl Virus',
            'symptoms': 'Yellowing, upward curling of leaves, stunted growth',
            'treatment': 'Insect control, remove infected plants',
            'severity': 'High',
            'prevention': 'Whitefly control, resistant varieties'
        },
        'Bacterial_spot': {
            'name': 'Bacterial Spot',
            'symptoms': 'Small, dark, scabby spots on fruits and leaves',
            'treatment': 'Copper-based bactericides',
            'severity': 'Medium',
            'prevention': 'Use clean seeds, avoid working when wet'
        },
        'Early_blight': {
            'name': 'Early Blight',
            'symptoms': 'Dark spots with target-like rings on older leaves',
            'treatment': 'Fungicide applications',
            'severity': 'Medium',
            'prevention': 'Crop rotation, proper spacing'
        },
        'healthy': {
            'name': 'Healthy Tomato',
            'symptoms': 'No signs of disease',
            'treatment': 'Regular care and monitoring',
            'severity': 'None',
            'prevention': 'Balanced fertilization'
        },
        'Late_blight': {
            'name': 'Late Blight',
            'symptoms': 'Water-soaked spots that spread rapidly',
            'treatment': 'Systemic fungicides, remove infected plants',
            'severity': 'High',
            'prevention': 'Avoid overhead watering'
        },
        'Leaf_Mold': {
            'name': 'Leaf Mold',
            'symptoms': 'Yellow spots on upper leaf surfaces, mold underneath',
            'treatment': 'Improve air circulation, fungicide sprays',
            'severity': 'Medium',
            'prevention': 'Reduce humidity, proper spacing'
        },
        'Septoria_leaf_spot': {
            'name': 'Septoria Leaf Spot',
            'symptoms': 'Small circular spots with dark borders',
            'treatment': 'Fungicide applications, remove infected leaves',
            'severity': 'Medium',
            'prevention': 'Crop rotation, clean debris'
        },
        'Spider_mites_Two_spotted_spider_mite': {
            'name': 'Spider Mites',
            'symptoms': 'Fine webbing, yellow stippling on leaves',
            'treatment': 'Miticide sprays, insecticidal soaps',
            'severity': 'Low',
            'prevention': 'Maintain humidity, regular monitoring'
        }
    }
}

def create_heatmap_image(original_image, disease_type):
    """Create a mock Grad-CAM heatmap based on disease type"""
    img = Image.open(original_image)
    width, height = img.size
    
    # Create a heatmap overlay
    heatmap = Image.new('RGBA', (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(heatmap)
    
    # Different heat patterns based on disease
    if 'healthy' in disease_type.lower():
        # Minimal heat for healthy plants
        for _ in range(5):
            x = random.randint(0, width)
            y = random.randint(0, height)
            radius = random.randint(10, 30)
            draw.ellipse([x-radius, y-radius, x+radius, y+radius], 
                        fill=(0, 255, 0, 50))  # Green for healthy
    else:
        # Disease patterns
        if 'spot' in disease_type.lower() or 'blight' in disease_type.lower():
            # Spot patterns
            for _ in range(15):
                x = random.randint(0, width)
                y = random.randint(0, height)
                radius = random.randint(5, 20)
                draw.ellipse([x-radius, y-radius, x+radius, y+radius], 
                            fill=(255, 0, 0, 100))  # Red for infection
        elif 'virus' in disease_type.lower():
            # Virus patterns - more spread out
            for _ in range(20):
                x = random.randint(0, width)
                y = random.randint(0, height)
                radius = random.randint(3, 15)
                draw.ellipse([x-radius, y-radius, x+radius, y+radius], 
                            fill=(255, 165, 0, 80))  # Orange for virus
    
    # Blend original image with heatmap
    result = Image.alpha_composite(img.convert('RGBA'), heatmap)
    return result

def predict_disease(image_path):
    """Mock disease prediction function"""
    # In a real application, this would use a trained ML model
    # For now, we'll randomly select a disease based on the image characteristics
    
    plants = ['Tomato', 'Potato', 'Pepper']
    plant = random.choice(plants)
    
    # Get available diseases for the selected plant
    available_diseases = list(DISEASE_DATABASE[plant].keys())
    disease_key = random.choice(available_diseases)
    disease_info = DISEASE_DATABASE[plant][disease_key]
    
    # Generate confidence score (higher for healthy plants)
    if disease_key == 'healthy':
        confidence = random.uniform(85, 98)
    else:
        confidence = random.uniform(75, 95)
    
    # Generate risk assessment
    severity_map = {'High': 'high', 'Medium': 'medium', 'Low': 'low', 'None': 'low'}
    risk_level = severity_map[disease_info['severity']]
    
    if risk_level == 'high':
        risk_value = 'High'
        risk_description = 'Immediate treatment required to prevent plant loss'
    elif risk_level == 'medium':
        risk_value = 'Medium'
        risk_description = 'Treatment recommended within 1-2 weeks'
    else:
        risk_value = 'Low'
        risk_description = 'Monitor condition and maintain preventive care'
    
    return {
        'plant': plant,
        'disease': disease_key,
        'disease_name': disease_info['name'],
        'confidence': round(confidence, 1),
        'status': 'healthy' if disease_key == 'healthy' else 'diseased',
        'description': disease_info['symptoms'],
        'risk_level': risk_level,
        'risk_value': risk_value,
        'risk_description': risk_description,
        'treatment_overview': disease_info['treatment'],
        'prevention': disease_info['prevention']
    }

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_image():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file:
        # Generate unique filename
        file_extension = os.path.splitext(file.filename)[1]
        filename = f"{uuid.uuid4()}{file_extension}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Predict disease
        prediction = predict_disease(filepath)
        
        # Create heatmap image
        heatmap_img = create_heatmap_image(filepath, prediction['disease'])
        
        # Convert images to base64 for response
        buffered_original = BytesIO()
        Image.open(filepath).save(buffered_original, format="PNG")
        original_b64 = base64.b64encode(buffered_original.getvalue()).decode()
        
        buffered_heatmap = BytesIO()
        heatmap_img.save(buffered_heatmap, format="PNG")
        heatmap_b64 = base64.b64encode(buffered_heatmap.getvalue()).decode()
        
        # Clean up uploaded file
        os.remove(filepath)
        
        # Generate infection locations
        infection_locations = []
        if prediction['status'] == 'diseased':
            locations = ['Leaf edges', 'Lower canopy', 'New growth', 'Stem base', 'Fruit surface']
            infection_locations = random.sample(locations, random.randint(2, 4))
        else:
            infection_locations = ['No infection detected']
        
        # Prepare response
        response = {
            'success': True,
            'prediction': prediction,
            'images': {
                'original': f"data:image/png;base64,{original_b64}",
                'heatmap': f"data:image/png;base64,{heatmap_b64}"
            },
            'infection_analysis': {
                'description': f"Infection patterns detected primarily on {random.choice(['leaves', 'stems', 'fruits'])}",
                'locations': infection_locations,
                'plant_confidence': 'Plant detected with high confidence'
            },
            'risk_assessment': {
                'infection_risk': {
                    'level': prediction['risk_level'],
                    'value': prediction['risk_value'],
                    'description': prediction['risk_description']
                },
                'spread_risk': {
                    'level': random.choice(['low', 'medium', 'high']),
                    'value': random.choice(['Low', 'Medium', 'High']),
                    'description': random.choice([
                        'Low risk of spreading to other plants',
                        'Moderate risk of spreading',
                        'High risk of spreading to nearby plants'
                    ])
                },
                'recovery_outlook': {
                    'level': 'high' if prediction['status'] == 'healthy' else random.choice(['medium', 'high']),
                    'value': 'Excellent' if prediction['status'] == 'healthy' else random.choice(['Good', 'Excellent']),
                    'description': 'Full recovery expected with proper care' if prediction['status'] == 'healthy' 
                                  else 'Good recovery outlook with immediate treatment'
                }
            }
        }
        
        return jsonify(response)

@app.route('/database')
def get_database():
    return jsonify(DISEASE_DATABASE)

@app.route('/sample/<sample_type>')
def get_sample_image(sample_type):
    """Generate sample images for demonstration"""
    # Create a simple colored image based on sample type
    width, height = 400, 300
    
    if 'tomato' in sample_type:
        if 'healthy' in sample_type:
            color = (76, 175, 80)  # Green
            text = "Healthy Tomato"
        else:
            color = (255, 152, 0)  # Orange
            text = "Tomato with Early Blight"
    elif 'potato' in sample_type:
        if 'healthy' in sample_type:
            color = (76, 175, 80)  # Green
            text = "Healthy Potato"
        else:
            color = (244, 67, 54)  # Red
            text = "Potato with Late Blight"
    elif 'pepper' in sample_type:
        if 'healthy' in sample_type:
            color = (76, 175, 80)  # Green
            text = "Healthy Pepper"
        else:
            color = (255, 152, 0)  # Orange
            text = "Pepper with Bacterial Spot"
    else:
        color = (33, 150, 243)  # Blue
        text = "Plant Image"
    
    # Create image
    img = Image.new('RGB', (width, height), color)
    draw = ImageDraw.Draw(img)
    
    # Add text (simplified - in production you'd use proper font)
    try:
        font = ImageFont.load_default()
        text_width = draw.textlength(text, font=font)
        position = ((width - text_width) // 2, height // 2)
        draw.text(position, text, fill=(255, 255, 255), font=font)
    except:
        # Fallback if font loading fails
        pass
    
    # Convert to base64
    buffered = BytesIO()
    img.save(buffered, format="PNG")
    img_b64 = base64.b64encode(buffered.getvalue()).decode()
    
    return jsonify({
        'image': f"data:image/png;base64,{img_b64}",
        'text': text
    })

@app.route('/treatment/<plant>/<disease>')
def get_treatment_plan(plant, disease):
    """Get detailed treatment plan for specific plant disease"""
    if plant in DISEASE_DATABASE and disease in DISEASE_DATABASE[plant]:
        disease_info = DISEASE_DATABASE[plant][disease]
        
        treatment_plan = {
            'overview': {
                'title': f"Treatment for {disease_info['name']} on {plant}",
                'description': disease_info['treatment'],
                'severity': disease_info['severity']
            },
            'immediate_actions': [
                "Isolate affected plant to prevent disease spread",
                "Remove severely infected leaves with sterilized tools",
                "Improve air circulation around the plant",
                "Avoid overhead watering to prevent moisture on leaves"
            ],
            'organic_treatments': [
                "Neem oil spray (2 tbsp per gallon of water)",
                "Baking soda solution (1 tbsp baking soda + 1 tsp mild soap per gallon)",
                "Copper-based organic fungicides"
            ],
            'chemical_treatments': [
                "Systemic fungicides as directed",
                "Copper-based bactericides for bacterial diseases",
                "Miticide sprays for spider mites"
            ],
            'supplements': [
                "Seaweed extract for plant immunity",
                "Compost tea for beneficial microbes",
                "Balanced fertilizer to support recovery"
            ],
            'prevention': disease_info['prevention'].split(', ')
        }
        
        return jsonify(treatment_plan)
    else:
        return jsonify({'error': 'Disease not found'}), 404

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)