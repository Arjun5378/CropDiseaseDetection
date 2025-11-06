import torch
from torchvision import transforms
from PIL import Image
import json
import os

class SimplePlantValidator:
    def __init__(self, model, class_names, disease_db_path="plant_disease_db.json", device: str = None, top_k: int = 3, results_dir: str = "results"):
        """
        Simple Plant Disease Validator - One image at a time
        
        Args:
            model: Your trained EfficientNet_CBAM model
            class_names: List of class names from your dataset
            disease_db_path: Path to disease database
        """
        self.model = model
        self.class_names = class_names
        # Device handling (cpu or cuda)
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # Move model to device and set eval
        try:
            self.model.to(self.device)
        except Exception:
            # Some wrapped models may not support .to(); ignore in that case
            pass
        self.model.eval()
        
        # Load disease database
        self.disease_db = self._load_disease_db(disease_db_path)
        
        self.top_k = max(1, int(top_k))
        # Results directory for optional saving
        self.results_dir = results_dir
        try:
            os.makedirs(self.results_dir, exist_ok=True)
        except Exception:
            pass

        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    
    def _load_disease_db(self, db_path):
        """Load disease database or create minimal one"""
        try:
            with open(db_path, 'r') as f:
                return json.load(f)
        except:
            print("⚠️  Using minimal disease database")
            return {
                "Tomato_Early_Blight": {
                    "disease_name": "Tomato Early Blight",
                    "plant_type": "Tomato",
                    "severity": "High",
                    "treatment": "Apply fungicide and remove affected leaves"
                }
            }
    
    def validate_image(self, image_path):
        """
        Validate a single plant image - MAIN FUNCTION
        
        Args:
            image_path: Full path to the plant image
            
        Returns:
            Complete validation summary
        """
        print("\n" + "🌱" * 50)
        print("🌱        PLANT DISEASE VALIDATOR        🌱")
        print("🌱" * 50)
        
        # Check if file exists
        if not os.path.exists(image_path):
            return self._error_result(f"❌ Image not found: {image_path}")
        
        try:
            # Load and predict
            image = Image.open(image_path).convert('RGB')
            prediction = self._predict(image)
            
            # Generate comprehensive results
            result = self._generate_validation_summary(prediction, image_path)
            
            # Display results
            self._display_results(result)
            # Optionally save a JSON copy of the result
            try:
                import json as _json, time as _time
                ts = _time.strftime('%Y%m%d_%H%M%S')
                out_path = os.path.join(self.results_dir, f"validation_{ts}.json")
                with open(out_path, 'w', encoding='utf-8') as _f:
                    _json.dump(result, _f, ensure_ascii=False, indent=2)
                self._print_info(f"Result saved to: {out_path}")
            except Exception:
                # non-fatal if saving fails
                pass

            return result
            
        except Exception as e:
            return self._error_result(f"❌ Error processing image: {str(e)}")
    
    def _predict(self, image):
        """Run model prediction"""
        input_tensor = self.transform(image).unsqueeze(0)
        # Move tensor to device if available
        input_tensor = input_tensor.to(self.device)

        with torch.no_grad():
            outputs = self.model(input_tensor)
            # Ensure outputs are on CPU for numpy/printing
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)

            # Get top-k predictions
            top_probs, top_indices = torch.topk(probabilities, self.top_k)
        
        # Build top-k list
        top_list = []
        for i in range(self.top_k):
            try:
                idx = top_indices[0][i].item()
                prob = top_probs[0][i].item()
                top_list.append({'class': self.class_names[idx], 'confidence': prob})
            except Exception:
                break

        return {
            'primary_class': self.class_names[predicted_idx.item()],
            'primary_confidence': float(confidence.item()),
            'top_predictions': top_list
        }
    
    def _generate_validation_summary(self, prediction, image_path):
        """Generate comprehensive validation summary"""
        primary_class = prediction['primary_class']
        confidence = prediction['primary_confidence']
        
        # Get disease information
        disease_info = self._get_disease_info(primary_class)
        
        # Determine status
        status = self._determine_status(confidence, disease_info['severity'])
        
        # Generate recommendations
        recommendations = self._generate_recommendations(disease_info, confidence)
        
        return {
            'image_path': image_path,
            'image_name': os.path.basename(image_path),
            'prediction': {
                'primary_class': primary_class,
                'confidence': confidence,
                'status': status
            },
            'disease_info': disease_info,
            'recommendations': recommendations,
            'risk_assessment': self._assess_risk(disease_info, confidence),
            'validation_summary': self._create_summary_message(primary_class, confidence, status)
        }
    
    def _get_disease_info(self, predicted_class):
        """Get disease information from database"""
        # Normalize predicted_class keys for lookup
        lookup_keys = [predicted_class, predicted_class.replace(' ', '_'), predicted_class.replace('__', '_')]
        lookup_keys += [k.lower() for k in lookup_keys]

        if "healthy" in predicted_class.lower():
            plant_name = predicted_class.split('_')[0] if '_' in predicted_class else "Plant"
            return {
                "disease_name": "Healthy",
                "plant_type": plant_name,
                "severity": "None",
                "description": "Plant is in healthy condition",
                "treatment": "Continue current care practices"
            }
        # Try multiple forms to find a match in the disease DB
        for key in lookup_keys:
            if key in self.disease_db:
                return self.disease_db[key]
        
        # Default for unknown diseases
        return {
            "disease_name": "Unknown Disease",
            "plant_type": "Unknown",
            "severity": "Unknown",
            "description": "Disease information not available",
            "treatment": "Consult agricultural expert"
        }
    
    def _determine_status(self, confidence, severity):
        """Determine validation status"""
        if confidence >= 0.9:
            confidence_level = "VERY HIGH"
        elif confidence >= 0.8:
            confidence_level = "HIGH"
        elif confidence >= 0.7:
            confidence_level = "MEDIUM"
        else:
            confidence_level = "LOW"
        
        if "healthy" in severity.lower():
            return "HEALTHY"
        elif confidence_level == "LOW":
            return "UNCERTAIN"
        elif severity in ["High", "Very High"]:
            return "CRITICAL"
        elif severity == "Medium":
            return "MODERATE"
        else:
            return "MILD"
    
    def _assess_risk(self, disease_info, confidence):
        """Assess risk level"""
        severity_weights = {
            'Very High': 1.0, 'High': 0.8, 'Medium': 0.6, 
            'Low': 0.4, 'None': 0.1, 'Unknown': 0.5
        }
        
        severity = disease_info.get('severity', 'Unknown')
        risk_score = severity_weights.get(severity, 0.5) * confidence * 100
        
        if risk_score >= 80:
            return "🚨 VERY HIGH RISK"
        elif risk_score >= 60:
            return "⚠️ HIGH RISK"
        elif risk_score >= 40:
            return "🔶 MEDIUM RISK"
        elif risk_score >= 20:
            return "📗 LOW RISK"
        else:
            return "✅ VERY LOW RISK"
    
    def _generate_recommendations(self, disease_info, confidence):
        """Generate treatment recommendations"""
        base_treatment = disease_info.get('treatment', 'Consult agricultural expert')
        
        recommendations = [base_treatment]
        
        # Add confidence-based recommendations
        if confidence < 0.7:
            recommendations.insert(0, "🔍 Consider additional verification due to lower confidence")
        
        # Add severity-based recommendations
        severity = disease_info.get('severity', 'Unknown')
        if severity in ['High', 'Very High']:
            recommendations.extend([
                "🚨 Isolate plant immediately",
                "📞 Contact plant expert",
                "📝 Monitor daily"
            ])
        elif severity == 'Medium':
            recommendations.extend([
                "🛡️ Begin treatment soon",
                "👀 Monitor every 3 days"
            ])
        
        return recommendations
    
    def _create_summary_message(self, predicted_class, confidence, status):
        """Create summary message"""
        confidence_pct = f"{confidence:.1%}"
        
        if status == "HEALTHY":
            return f"✅ EXCELLENT! Plant is healthy (Confidence: {confidence_pct})"
        elif status == "CRITICAL":
            return f"🚨 CRITICAL! {predicted_class} detected (Confidence: {confidence_pct}) - URGENT ACTION NEEDED!"
        elif status == "MODERATE":
            return f"⚠️  ALERT: {predicted_class} detected (Confidence: {confidence_pct}) - Treatment recommended"
        elif status == "MILD":
            return f"📗 NOTICE: {predicted_class} detected (Confidence: {confidence_pct}) - Monitor closely"
        else:
            return f"🔶 UNCERTAIN: Possible {predicted_class} (Confidence: {confidence_pct}) - Verification suggested"
    
    def _display_results(self, result):
        """Display comprehensive results to user"""
        print(f"\n📊 VALIDATION COMPLETE")
        print("=" * 60)
        
        # Main summary
        print(f"🎯 {result['validation_summary']}")
        print(f"📁 Image: {result['image_name']}")
        
        # Disease information
        print(f"\n🌿 PLANT INFORMATION:")
        print(f"   • Type: {result['disease_info']['plant_type']}")
        print(f"   • Condition: {result['disease_info']['disease_name']}")
        print(f"   • Severity: {result['disease_info']['severity']}")
        print(f"   • Description: {result['disease_info']['description']}")
        
        # Confidence and risk
        print(f"\n📈 ANALYSIS METRICS:")
        print(f"   • Confidence: {result['prediction']['confidence']:.3f}")
        print(f"   • Status: {result['prediction']['status']}")
        print(f"   • Risk Level: {result['risk_assessment']}")
        
        # Recommendations
        print(f"\n💡 RECOMMENDATIONS:")
        for i, rec in enumerate(result['recommendations'], 1):
            print(f"   {i}. {rec}")
        
        print("=" * 60)
        print("✅ Validation completed successfully!\n")

    def _print_info(self, message: str):
        """Simple info printer (placeholder for logger)."""
        try:
            print(message)
        except Exception:
            pass
    
    def _error_result(self, message):
        """Create error result"""
        print(f"\n{message}")
        return {'error': message}


# USAGE EXAMPLE - Add this to your main project
def main():
    """
    Example of how to use the SimplePlantValidator in your project
    """
    # After training your model, initialize the validator:
    # validator = SimplePlantValidator(model, train_dataset.classes)
    
    # Then validate images like this:
    # result = validator.validate_image("/path/to/your/plant/image.jpg")
    
    print("Simple Plant Validator - Ready to use!")
    print("Usage: validator.validate_image('path/to/image.jpg')")


# Quick test function
def test_validator(validator, test_image_path):
    """
    Test the validator with a specific image
    """
    if os.path.exists(test_image_path):
        print(f"🔍 Testing with: {test_image_path}")
        result = validator.validate_image(test_image_path)
        return result
    else:
        print(f"❌ Test image not found: {test_image_path}")
        return None


if __name__ == "__main__":
    # This demonstrates how to integrate with your existing code
    print("🌱 Simple Plant Disease Validator")
    print("💡 Add this class to your project and use:")
    print("   validator = SimplePlantValidator(model, class_names)")
    print("   result = validator.validate_image('path/to/image.jpg')")