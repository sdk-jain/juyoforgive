"""
Azure Face API Integration for Autism Support System
Complete system for face recognition training and identification of autistic children
"""

import os
import time
import uuid
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import glob

from azure.core.credentials import AzureKeyCredential
from azure.ai.vision.face import FaceAdministrationClient, FaceClient
from azure.ai.vision.face.models import (
    FaceAttributeTypeRecognition04, 
    FaceDetectionModel, 
    FaceRecognitionModel, 
    QualityForRecognition
)

from crud_api import ChildrenCRUDAPI

# Remove below before deployment
os.environ["FACE_APIKEY"] = "your_face_api_key"
os.environ["FACE_ENDPOINT"] = "your_face_api_endpoint"


class FaceRecognitionSystem:
    """
    Complete Face Recognition System for Autism Support
    Handles training on image folders and real-time identification
    """
    
    def __init__(self, 
                 face_api_key: str = None, 
                 face_endpoint: str = None,
                 person_group_id: str = "autism_support_children"):
        """
        Initialize Face Recognition System
        
        Args:
            face_api_key: Azure Face API key (defaults to environment variable)
            face_endpoint: Azure Face API endpoint (defaults to environment variable)
            person_group_id: Unique identifier for the person group
        """
        # Get credentials from environment or parameters
        self.face_api_key = face_api_key or os.environ.get("FACE_APIKEY")
        self.face_endpoint = face_endpoint or os.environ.get("FACE_ENDPOINT")
        
        if not self.face_api_key or not self.face_endpoint:
            raise ValueError(
                "Face API credentials not found. Please set FACE_APIKEY and FACE_ENDPOINT environment variables "
                "or pass them as parameters."
            )
        
        self.person_group_id = person_group_id
        self.person_id_to_child_id = {}  # Maps Azure person IDs to our child IDs
        self.child_id_to_person_id = {}  # Maps our child IDs to Azure person IDs
        
        # Initialize Azure Face clients
        self.face_admin_client = FaceAdministrationClient(
            endpoint=self.face_endpoint, 
            credential=AzureKeyCredential(self.face_api_key)
        )
        self.face_client = FaceClient(
            endpoint=self.face_endpoint, 
            credential=AzureKeyCredential(self.face_api_key)
        )
        
        # Initialize CRUD API for child data
        self.crud_api = ChildrenCRUDAPI()
        
        print(f"✅ Face Recognition System initialized")
        print(f"   📍 Endpoint: {self.face_endpoint}")
        print(f"   👥 Person Group ID: {self.person_group_id}")
    
    def setup_person_group(self) -> bool:
        """
        Create or recreate the person group for face training
        
        Returns:
            True if successful, False otherwise
        """
        try:
            # Try to delete existing person group (in case it exists)
            try:
                self.face_admin_client.large_person_group.delete(self.person_group_id)
                print(f"🗑️ Deleted existing person group: {self.person_group_id}")
                time.sleep(2)  # Wait for deletion to complete
            except Exception:
                pass  # Person group might not exist, which is fine
            
            # Create new person group
            self.face_admin_client.large_person_group.create(
                large_person_group_id=self.person_group_id,
                name="Autism Support Children",
                recognition_model=FaceRecognitionModel.RECOGNITION04,
            )
            
            print(f"✅ Created person group: {self.person_group_id}")
            return True
            
        except Exception as e:
            print(f"❌ Error setting up person group: {e}")
            return False
    
    def train_from_folder(self, training_folder: str) -> Dict[str, Any]:
        """
        Train the face recognition system from a folder of images
        
        Expected folder structure:
        training_folder/
        ├── child_1/
        │   ├── image1.jpg
        │   ├── image2.jpg
        │   └── ...
        ├── child_2/
        │   ├── image1.jpg
        │   └── ...
        └── child_3/
            └── ...
        
        Args:
            training_folder: Path to folder containing child image subfolders
            
        Returns:
            Training results summary
        """
        print(f"🎓 Starting training from folder: {training_folder}")
        
        training_results = {
            "success": False,
            "children_trained": 0,
            "total_images_processed": 0,
            "training_details": {},
            "errors": []
        }
        
        try:
            # Setup person group
            if not self.setup_person_group():
                training_results["errors"].append("Failed to setup person group")
                return training_results
            
            training_folder_path = Path(training_folder)
            if not training_folder_path.exists():
                training_results["errors"].append(f"Training folder not found: {training_folder}")
                return training_results
            
            # Get all child folders
            child_folders = [f for f in training_folder_path.iterdir() if f.is_dir()]
            if not child_folders:
                training_results["errors"].append("No child folders found in training directory")
                return training_results
            
            print(f"📁 Found {len(child_folders)} child folders")
            
            # Process each child folder
            for child_folder in child_folders:
                child_id = child_folder.name  # Use folder name as child_id
                print(f"\n👤 Processing child: {child_id}")
                
                # Create person in Azure Face API
                try:
                    person = self.face_admin_client.large_person_group.create_person(
                        large_person_group_id=self.person_group_id,
                        name=f"Child_{child_id}",
                    )
                    
                    # Store mapping between our child_id and Azure person_id
                    self.person_id_to_child_id[person.person_id] = child_id
                    self.child_id_to_person_id[child_id] = person.person_id
                    
                    print(f"   ✅ Created person in Azure: {person.person_id}")
                    
                except Exception as e:
                    error_msg = f"Failed to create person for child {child_id}: {e}"
                    training_results["errors"].append(error_msg)
                    print(f"   ❌ {error_msg}")
                    continue
                
                # Process images for this child
                image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
                image_files = []
                for ext in image_extensions:
                    image_files.extend(child_folder.glob(ext))
                    image_files.extend(child_folder.glob(ext.upper()))
                
                if not image_files:
                    error_msg = f"No images found for child {child_id}"
                    training_results["errors"].append(error_msg)
                    print(f"   ⚠️ {error_msg}")
                    continue
                
                print(f"   📸 Found {len(image_files)} images")
                
                # Add each image to the person
                images_added = 0
                for image_file in image_files:
                    try:
                        success = self._add_image_to_person(str(image_file), person.person_id)
                        if success:
                            images_added += 1
                            training_results["total_images_processed"] += 1
                        
                        # Add small delay to avoid rate limiting
                        time.sleep(0.5)
                        
                    except Exception as e:
                        error_msg = f"Failed to process image {image_file.name} for child {child_id}: {e}"
                        training_results["errors"].append(error_msg)
                        print(f"   ⚠️ {error_msg}")
                
                training_results["training_details"][child_id] = {
                    "person_id": person.person_id,
                    "images_found": len(image_files),
                    "images_added": images_added
                }
                
                if images_added > 0:
                    training_results["children_trained"] += 1
                    print(f"   ✅ Added {images_added}/{len(image_files)} images for child {child_id}")
                else:
                    print(f"   ❌ No valid images added for child {child_id}")
            
            # Train the person group
            if training_results["children_trained"] > 0:
                print(f"\n🎯 Training person group with {training_results['children_trained']} children...")
                
                poller = self.face_admin_client.large_person_group.begin_train(
                    large_person_group_id=self.person_group_id,
                    polling_interval=5,
                )
                
                poller.wait()
                print(f"✅ Training completed successfully!")
                training_results["success"] = True
            else:
                training_results["errors"].append("No children were successfully trained")
            
        except Exception as e:
            error_msg = f"Training failed with error: {e}"
            training_results["errors"].append(error_msg)
            print(f"❌ {error_msg}")
        
        return training_results
    
    def _add_image_to_person(self, image_path: str, person_id: str) -> bool:
        """
        Add a single image to a person in the person group
        
        Args:
            image_path: Path to the image file
            person_id: Azure person ID
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # First, detect faces to check quality
            with open(image_path, 'rb') as image_data:
                detected_faces = self.face_client.detect(
                    image_content=image_data.read(),
                    detection_model=FaceDetectionModel.DETECTION03,
                    recognition_model=FaceRecognitionModel.RECOGNITION04,
                    return_face_id=True,
                    return_face_attributes=[FaceAttributeTypeRecognition04.QUALITY_FOR_RECOGNITION],
                )
            
            # Check if we have exactly one face of sufficient quality
            if len(detected_faces) != 1:
                print(f"      ⚠️ Skipping {Path(image_path).name}: Found {len(detected_faces)} faces (need exactly 1)")
                return False
            
            face = detected_faces[0]
            if face.face_attributes.quality_for_recognition == QualityForRecognition.LOW:
                print(f"      ⚠️ Skipping {Path(image_path).name}: Low quality face")
                return False
            
            # Add face to person
            with open(image_path, 'rb') as image_data:
                self.face_admin_client.large_person_group.add_face(
                    large_person_group_id=self.person_group_id,
                    person_id=person_id,
                    image_content=image_data.read(),
                    detection_model=FaceDetectionModel.DETECTION03,
                )
            
            print(f"      ✅ Added {Path(image_path).name}")
            return True
            
        except Exception as e:
            print(f"      ❌ Failed to add {Path(image_path).name}: {e}")
            return False
    
    def identify_face(self, test_image_path: str) -> Dict[str, Any]:
        """
        Identify a face in a test image and return child information
        
        Args:
            test_image_path: Path to the test image
            
        Returns:
            Identification results with child data
        """
        print(f"🔍 Identifying face in: {test_image_path}")
        
        identification_result = {
            "success": False,
            "child_id": None,
            "child_data": None,
            "confidence": 0.0,
            "face_detected": False,
            "error": None
        }
        
        try:
            # Detect faces in the test image
            with open(test_image_path, 'rb') as image_data:
                detected_faces = self.face_client.detect(
                    image_content=image_data.read(),
                    detection_model=FaceDetectionModel.DETECTION03,
                    recognition_model=FaceRecognitionModel.RECOGNITION04,
                    return_face_id=True,
                    return_face_attributes=[FaceAttributeTypeRecognition04.QUALITY_FOR_RECOGNITION],
                )
            
            if not detected_faces:
                identification_result["error"] = "No faces detected in the image"
                return identification_result
            
            identification_result["face_detected"] = True
            
            # Filter faces by quality
            valid_face_ids = []
            for face in detected_faces:
                if face.face_attributes.quality_for_recognition != QualityForRecognition.LOW:
                    valid_face_ids.append(face.face_id)
            
            if not valid_face_ids:
                identification_result["error"] = "No faces of sufficient quality detected"
                return identification_result
            
            print(f"   📸 Detected {len(valid_face_ids)} valid face(s)")
            
            # Identify faces against the person group
            identify_results = self.face_client.identify_from_large_person_group(
                face_ids=valid_face_ids,
                large_person_group_id=self.person_group_id,
            )
            
            # Find the best match
            best_match = None
            best_confidence = 0.0
            
            for identify_result in identify_results:
                if identify_result.candidates:
                    candidate = identify_result.candidates[0]  # Get the top candidate
                    if candidate.confidence > best_confidence:
                        best_match = candidate
                        best_confidence = candidate.confidence
            
            if best_match and best_confidence > 0.5:  # Confidence threshold
                # Get child_id from Azure person_id
                azure_person_id = best_match.person_id
                child_id = self.person_id_to_child_id.get(azure_person_id)
                
                if child_id:
                    # Get child data from CRUD API
                    child_response = self.crud_api.camera_recognize_child(child_id)
                    
                    identification_result.update({
                        "success": True,
                        "child_id": child_id,
                        "confidence": best_confidence,
                        "child_data": child_response.get("data") if child_response.get("success") else None
                    })
                    
                    print(f"   ✅ Identified child: {child_id} (confidence: {best_confidence:.3f})")
                else:
                    identification_result["error"] = f"Child ID not found for Azure person {azure_person_id}"
            else:
                identification_result["error"] = f"No confident match found (best confidence: {best_confidence:.3f})"
            
        except Exception as e:
            identification_result["error"] = f"Identification failed: {e}"
            print(f"   ❌ {identification_result['error']}")
        
        return identification_result
    
    def get_person_group_status(self) -> Dict[str, Any]:
        """
        Get status information about the trained person group
        
        Returns:
            Person group status and statistics
        """
        try:
            # Get person group info
            person_group = self.face_admin_client.large_person_group.get(self.person_group_id)
            
            # Get training status
            training_status = self.face_admin_client.large_person_group.get_training_status(self.person_group_id)
            
            # Get list of persons
            persons = self.face_admin_client.large_person_group.get_persons(self.person_group_id)
            
            return {
                "success": True,
                "person_group_name": person_group.name,
                "recognition_model": person_group.recognition_model,
                "training_status": training_status.status,
                "total_persons": len(persons),
                "persons": [
                    {
                        "person_id": person.person_id,
                        "name": person.name,
                        "child_id": self.person_id_to_child_id.get(person.person_id, "unknown")
                    }
                    for person in persons
                ]
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to get person group status: {e}"
            }
    
    def cleanup_person_group(self) -> bool:
        """
        Delete the person group (cleanup)
        
        Returns:
            True if successful, False otherwise
        """
        try:
            self.face_admin_client.large_person_group.delete(self.person_group_id)
            print(f"🗑️ Deleted person group: {self.person_group_id}")
            return True
        except Exception as e:
            print(f"❌ Failed to delete person group: {e}")
            return False


def create_sample_training_data():
    """Create sample training folder structure with placeholder information"""
    training_folder = Path("training_images")
    
    # Create training folder structure
    child_folders = ["1", "2", "3"]
    
    for child_id in child_folders:
        child_folder = training_folder / child_id
        child_folder.mkdir(parents=True, exist_ok=True)
        
        # Create a placeholder info file
        info_file = child_folder / "README.txt"
        with open(info_file, 'w', encoding='utf-8') as f:
            f.write(f"""Training Images for Child {child_id}
=====================================

Place JPG/PNG images of the child in this folder.
Requirements:
- Clear face visible
- Good lighting
- Single person per image
- Multiple angles recommended (front, side, etc.)
- Minimum 2-3 images, recommended 5-10 images

Example files:
- child_{child_id}_front.jpg
- child_{child_id}_side.jpg
- child_{child_id}_smile.jpg
""")
    
    # Create main README
    main_readme = training_folder / "README.txt"
    with open(main_readme, 'w', encoding='utf-8') as f:
        f.write("""Face Recognition Training Images
===================================

This folder contains training images for the autism support face recognition system.

Structure:
- 1/          # Images for child with ID "1"
- 2/          # Images for child with ID "2" 
- 3/          # Images for child with ID "3"
- ...

Each child folder should contain multiple clear images of that child's face.

To use:
1. Add training images to appropriate child folders
2. Run: face_system.train_from_folder("training_images")
3. Test with: face_system.identify_face("test_image.jpg")

Image Requirements:
- Format: JPG, PNG, BMP
- Single clear face per image
- Good lighting and resolution
- Multiple angles recommended
- 2-10 images per child
""")
    
    print(f"📁 Created sample training folder structure at: {training_folder.absolute()}")
    return str(training_folder)


def demonstrate_face_recognition_system():
    """Demonstrate the complete face recognition workflow"""
    print("=== Azure Face API Integration Demo ===\n")
    
    # Check for environment variables
    if not os.environ.get("FACE_APIKEY") or not os.environ.get("FACE_ENDPOINT"):
        print("⚠️ Azure Face API credentials not found!")
        print("Please set the following environment variables:")
        print("   FACE_APIKEY=<your_azure_face_api_key>")
        print("   FACE_ENDPOINT=<your_azure_face_endpoint>")
        print("\nFor testing without Azure credentials, this demo will simulate the workflow.")
        print("\n" + "="*60)
        
        # Simulate the workflow without actual API calls
        demonstrate_simulated_workflow()
        return
    
    try:
        # Initialize face recognition system
        print("🔧 Initializing Face Recognition System...")
        face_system = FaceRecognitionSystem()
        
        # Create sample training folder structure
        print("\n📁 Setting up training folder structure...")
        training_folder = create_sample_training_data()
        
        print(f"""
📋 Next Steps for Complete Setup:

1. Add Training Images:
   - Place child images in: {training_folder}/1/, {training_folder}/2/, {training_folder}/3/
   - Use clear, well-lit photos with single faces
   - 2-10 images per child recommended

2. Train the System:
   training_results = face_system.train_from_folder("{training_folder}")

3. Test Recognition:
   result = face_system.identify_face("test_image.jpg")
   if result["success"]:
       child_id = result["child_id"]
       child_data = result["child_data"]

4. Get Child Information:
   child_context = crud_api.camera_recognize_child(child_id)
""")
        
        # Check person group status
        print("\n📊 Current System Status:")
        status = face_system.get_person_group_status()
        if status["success"]:
            print(f"   Person Group: {status['person_group_name']}")
            print(f"   Total Persons: {status['total_persons']}")
            print(f"   Training Status: {status['training_status']}")
        else:
            print(f"   Status: {status['error']}")
        
        print(f"\n✅ Face Recognition System ready for training!")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        print("\nThis is likely due to missing Azure Face API credentials.")
        print("Please set FACE_APIKEY and FACE_ENDPOINT environment variables.")


def demonstrate_simulated_workflow():
    """Demonstrate the workflow without actual Azure API calls"""
    print("🎭 Simulated Face Recognition Workflow:\n")
    
    # Create CRUD API for demonstration
    crud_api = ChildrenCRUDAPI()
    
    print("1. 📁 Training Phase (Simulated):")
    print("   - Reading images from training_images/1/, training_images/2/, training_images/3/")
    print("   - Creating person profiles in Azure Face API")
    print("   - Adding face images to each person")
    print("   - Training the recognition model")
    print("   ✅ Training completed with 3 children")
    
    print("\n2. 🔍 Identification Phase (Simulated):")
    print("   - Camera captures test image")
    print("   - Azure Face API detects and identifies face")
    print("   - Returns person ID mapping to child_id: '1'")
    
    print("\n3. 📋 Data Retrieval Phase (Real):")
    # This part uses real CRUD API
    child_response = crud_api.camera_recognize_child("1")
    if child_response["success"]:
        child_info = child_response["data"]["child_info"]
        interaction_guide = child_response["data"]["interaction_guidelines"]
        sensory_info = child_response["data"]["sensory_considerations"]
        
        print(f"   ✅ Retrieved data for: {child_info['name']}")
        print(f"   📊 Age: {child_info['age']}, Severity: {child_info['autism_severity']}")
        print(f"   💬 Communication: {interaction_guide['communication_style']}")
        print(f"   🎵 Sound Sensitivity: {sensory_info['sound_sensitivity']}")
        print(f"   🧘 Calming Activities: {', '.join(sensory_info['calming_activities'][:2])}")
    
    print("\n4. 📝 Interaction Logging (Real):")
    log_response = crud_api.camera_log_interaction(
        "1", 
        "recognition", 
        "Child identified via face recognition system - confidence: 0.95"
    )
    if log_response["success"]:
        print("   ✅ Face recognition event logged successfully")
    
    print(f"\n🎉 Complete E2E workflow demonstrated!")


if __name__ == "__main__":
    frs = FaceRecognitionSystem()
    #frs.train_from_folder("training_images")

    res = frs.identify_face("test_image.jpg")
    print(res)