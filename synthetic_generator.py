#!/usr/bin/env python3
"""
Synthetic Data Generator using GANs
Generates synthetic surveillance video data for edge cases and training
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional
import os
import json
from datetime import datetime

class Generator(nn.Module):
    """GAN Generator for video frames"""
    
    def __init__(self, latent_dim=100, channels=3):
        super(Generator, self).__init__()
        
        self.latent_dim = latent_dim
        self.channels = channels
        
        # Generator architecture
        self.main = nn.Sequential(
            # Input: latent_dim x 1 x 1
            nn.ConvTranspose2d(latent_dim, 512, 4, 1, 0, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            # State: 512 x 4 x 4
            
            nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            # State: 256 x 8 x 8
            
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            # State: 128 x 16 x 16
            
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            # State: 64 x 32 x 32
            
            nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            # State: 32 x 64 x 64
            
            nn.ConvTranspose2d(32, channels, 4, 2, 1, bias=False),
            nn.Tanh()
            # Output: channels x 128 x 128
        )
    
    def forward(self, x):
        return self.main(x)

class Discriminator(nn.Module):
    """GAN Discriminator for video frames"""
    
    def __init__(self, channels=3):
        super(Discriminator, self).__init__()
        
        self.channels = channels
        
        # Discriminator architecture
        self.main = nn.Sequential(
            # Input: channels x 128 x 128
            nn.Conv2d(channels, 64, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # State: 64 x 64 x 64
            
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # State: 128 x 32 x 32
            
            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            # State: 256 x 16 x 16
            
            nn.Conv2d(256, 512, 4, 2, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            # State: 512 x 8 x 8
            
            nn.Conv2d(512, 1, 4, 2, 1, bias=False),
            nn.Sigmoid()
            # Output: 1 x 4 x 4
        )
    
    def forward(self, x):
        return self.main(x)

class SyntheticDataGenerator:
    """Synthetic data generator using GANs"""
    
    def __init__(self, config=None):
        """
        Initialize the synthetic data generator
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        
        # GAN parameters
        self.latent_dim = self.config.get('latent_dim', 100)
        self.batch_size = self.config.get('batch_size', 16)
        self.num_epochs = self.config.get('num_epochs', 100)
        self.lr = self.config.get('learning_rate', 0.0002)
        self.beta1 = self.config.get('beta1', 0.5)
        
        # Device configuration
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🔧 Using device: {self.device}")
        
        # Initialize models
        self.generator = Generator(self.latent_dim, channels=3).to(self.device)
        self.discriminator = Discriminator(channels=3).to(self.device)
        
        # Initialize optimizers
        self.g_optimizer = optim.Adam(
            self.generator.parameters(), 
            lr=self.lr, 
            betas=(self.beta1, 0.999)
        )
        self.d_optimizer = optim.Adam(
            self.discriminator.parameters(), 
            lr=self.lr, 
            betas=(self.beta1, 0.999)
        )
        
        # Loss function
        self.criterion = nn.BCELoss()
        
        # Training history
        self.g_losses = []
        self.d_losses = []
        
        # Output directory
        self.output_dir = self.config.get('output_dir', 'synthetic_data')
        os.makedirs(self.output_dir, exist_ok=True)
        
        print("🎨 Synthetic Data Generator Initialized!")
        print(f"Output directory: {self.output_dir}")
    
    def preprocess_data(self, data_path: str) -> torch.Tensor:
        """
        Preprocess training data
        
        Args:
            data_path: Path to training data directory
            
        Returns:
            Preprocessed tensor data
        """
        print("🔄 Preprocessing training data...")
        
        # Load and preprocess images
        image_paths = []
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            image_paths.extend(self._get_image_paths(data_path, ext))
        
        if not image_paths:
            print("❌ No training images found!")
            return None
        
        print(f"📸 Found {len(image_paths)} training images")
        
        # Load and resize images
        processed_images = []
        for img_path in image_paths[:100]:  # Limit to 100 images for training
            try:
                img = cv2.imread(img_path)
                if img is not None:
                    # Resize to 128x128
                    img = cv2.resize(img, (128, 128))
                    # Convert BGR to RGB
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    # Normalize to [-1, 1]
                    img = (img.astype(np.float32) / 127.5) - 1.0
                    processed_images.append(img)
            except Exception as e:
                print(f"⚠️ Error processing {img_path}: {e}")
        
        if not processed_images:
            print("❌ No images could be processed!")
            return None
        
        # Convert to tensor
        data_tensor = torch.FloatTensor(np.array(processed_images))
        # Transpose to (batch, channels, height, width)
        data_tensor = data_tensor.permute(0, 3, 1, 2)
        
        print(f"✅ Preprocessed {len(processed_images)} images")
        return data_tensor
    
    def _get_image_paths(self, directory: str, pattern: str) -> List[str]:
        """Get image file paths from directory"""
        import glob
        return glob.glob(os.path.join(directory, '**', pattern), recursive=True)
    
    def train_gan(self, training_data: torch.Tensor):
        """
        Train the GAN
        
        Args:
            training_data: Preprocessed training data
        """
        print("🚀 Starting GAN training...")
        
        # Create data loader
        dataset = TensorDataset(training_data)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        
        # Training loop
        for epoch in range(self.num_epochs):
            g_loss_epoch = 0.0
            d_loss_epoch = 0.0
            
            for i, (real_images,) in enumerate(dataloader):
                real_images = real_images.to(self.device)
                batch_size = real_images.size(0)
                
                # Ground truth labels
                real_labels = torch.ones(batch_size, 1, 4, 4).to(self.device)
                fake_labels = torch.zeros(batch_size, 1, 4, 4).to(self.device)
                
                # Train Discriminator
                self.d_optimizer.zero_grad()
                
                # Real images
                real_outputs = self.discriminator(real_images)
                d_loss_real = self.criterion(real_outputs, real_labels)
                
                # Fake images
                noise = torch.randn(batch_size, self.latent_dim, 1, 1).to(self.device)
                fake_images = self.generator(noise)
                fake_outputs = self.discriminator(fake_images.detach())
                d_loss_fake = self.criterion(fake_outputs, fake_labels)
                
                d_loss = d_loss_real + d_loss_fake
                d_loss.backward()
                self.d_optimizer.step()
                
                # Train Generator
                self.g_optimizer.zero_grad()
                
                fake_outputs = self.discriminator(fake_images)
                g_loss = self.criterion(fake_outputs, real_labels)
                g_loss.backward()
                self.g_optimizer.step()
                
                # Accumulate losses
                g_loss_epoch += g_loss.item()
                d_loss_epoch += d_loss.item()
            
            # Calculate average losses
            avg_g_loss = g_loss_epoch / len(dataloader)
            avg_d_loss = d_loss_epoch / len(dataloader)
            
            self.g_losses.append(avg_g_loss)
            self.d_losses.append(avg_d_loss)
            
            # Print progress
            if (epoch + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{self.num_epochs}] - "
                      f"G Loss: {avg_g_loss:.4f}, D Loss: {avg_d_loss:.4f}")
            
            # Save sample images
            if (epoch + 1) % 20 == 0:
                self._save_sample_images(epoch + 1)
        
        print("✅ GAN training completed!")
        self._save_training_plots()
    
    def _save_sample_images(self, epoch: int):
        """Save sample generated images"""
        self.generator.eval()
        with torch.no_grad():
            noise = torch.randn(16, self.latent_dim, 1, 1).to(self.device)
            fake_images = self.generator(noise)
            
            # Convert to numpy and denormalize
            fake_images = fake_images.cpu().numpy()
            fake_images = ((fake_images + 1) * 127.5).astype(np.uint8)
            
            # Save images
            sample_dir = os.path.join(self.output_dir, f"epoch_{epoch}")
            os.makedirs(sample_dir, exist_ok=True)
            
            for i, img in enumerate(fake_images):
                img = np.transpose(img, (1, 2, 0))  # CHW -> HWC
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(sample_dir, f"sample_{i:02d}.jpg"), img)
    
    def _save_training_plots(self):
        """Save training loss plots"""
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(self.g_losses, label='Generator Loss')
        plt.title('Generator Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.plot(self.d_losses, label='Discriminator Loss')
        plt.title('Discriminator Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'training_losses.png'))
        plt.close()
    
    def generate_synthetic_video(self, num_frames: int = 100, fps: int = 30) -> str:
        """
        Generate synthetic video
        
        Args:
            num_frames: Number of frames to generate
            fps: Frames per second
            
        Returns:
            Path to generated video
        """
        print(f"🎬 Generating synthetic video: {num_frames} frames at {fps} FPS")
        
        self.generator.eval()
        
        # Generate frames
        frames = []
        with torch.no_grad():
            for i in range(0, num_frames, self.batch_size):
                batch_size = min(self.batch_size, num_frames - i)
                noise = torch.randn(batch_size, self.latent_dim, 1, 1).to(self.device)
                fake_images = self.generator(noise)
                
                # Convert to numpy
                batch_frames = fake_images.cpu().numpy()
                batch_frames = ((batch_frames + 1) * 127.5).astype(np.uint8)
                
                for frame in batch_frames:
                    frame = np.transpose(frame, (1, 2, 0))  # CHW -> HWC
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    frames.append(frame)
        
        # Create video
        if frames:
            output_path = os.path.join(self.output_dir, f"synthetic_video_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4")
            
            height, width = frames[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            for frame in frames:
                out.write(frame)
            
            out.release()
            print(f"✅ Synthetic video saved: {output_path}")
            return output_path
        
        return None
    
    def generate_anomaly_scenarios(self, num_scenarios: int = 10) -> List[str]:
        """
        Generate synthetic anomaly scenarios
        
        Args:
            num_scenarios: Number of scenarios to generate
            
        Returns:
            List of generated video paths
        """
        print(f"🚨 Generating {num_scenarios} anomaly scenarios...")
        
        scenario_paths = []
        
        # Define different anomaly types
        anomaly_types = [
            'loitering',
            'sudden_movement',
            'crowd_formation',
            'object_abandonment'
        ]
        
        for i in range(num_scenarios):
            anomaly_type = anomaly_types[i % len(anomaly_types)]
            print(f"Generating {anomaly_type} scenario {i+1}/{num_scenarios}")
            
            # Generate scenario-specific video
            video_path = self._generate_anomaly_scenario(anomaly_type, i+1)
            if video_path:
                scenario_paths.append(video_path)
        
        print(f"✅ Generated {len(scenario_paths)} anomaly scenarios")
        return scenario_paths
    
    def _generate_anomaly_scenario(self, anomaly_type: str, scenario_id: int) -> Optional[str]:
        """Generate a specific anomaly scenario"""
        try:
            # Generate base frames
            num_frames = 60  # 2 seconds at 30 FPS
            
            self.generator.eval()
            frames = []
            
            with torch.no_grad():
                for i in range(num_frames):
                    # Create controlled noise for consistent scenario
                    base_noise = torch.randn(1, self.latent_dim, 1, 1).to(self.device)
                    
                    # Modify noise based on anomaly type and frame
                    if anomaly_type == 'loitering':
                        # Slow movement
                        noise = base_noise + 0.1 * torch.sin(torch.tensor(i * 0.1)) * torch.randn_like(base_noise)
                    elif anomaly_type == 'sudden_movement':
                        # Sudden changes
                        if i == num_frames // 2:
                            noise = base_noise + 0.5 * torch.randn_like(base_noise)
                        else:
                            noise = base_noise
                    elif anomaly_type == 'crowd_formation':
                        # Multiple objects
                        noise = base_noise + 0.2 * torch.randn_like(base_noise)
                    else:
                        # Default
                        noise = base_noise
                    
                    fake_image = self.generator(noise)
                    frame = fake_image.cpu().numpy()[0]
                    frame = ((frame + 1) * 127.5).astype(np.uint8)
                    frame = np.transpose(frame, (1, 2, 0))
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    frames.append(frame)
            
            # Save scenario video
            output_path = os.path.join(
                self.output_dir, 
                f"anomaly_{anomaly_type}_{scenario_id:02d}.mp4"
            )
            
            height, width = frames[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, 30, (width, height))
            
            for frame in frames:
                out.write(frame)
            
            out.release()
            return output_path
            
        except Exception as e:
            print(f"❌ Error generating {anomaly_type} scenario: {e}")
            return None
    
    def save_models(self, output_dir: str = None):
        """Save trained models"""
        if output_dir is None:
            output_dir = os.path.join(self.output_dir, 'models')
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Save generator
        torch.save(self.generator.state_dict(), 
                  os.path.join(output_dir, 'generator.pth'))
        
        # Save discriminator
        torch.save(self.discriminator.state_dict(), 
                  os.path.join(output_dir, 'discriminator.pth'))
        
        # Save configuration
        config = {
            'latent_dim': self.latent_dim,
            'batch_size': self.batch_size,
            'learning_rate': self.lr,
            'beta1': self.beta1,
            'training_history': {
                'g_losses': self.g_losses,
                'd_losses': self.d_losses
            }
        }
        
        with open(os.path.join(output_dir, 'config.json'), 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"💾 Models saved to: {output_dir}")
    
    def load_models(self, model_dir: str):
        """Load pre-trained models"""
        try:
            # Load generator
            generator_path = os.path.join(model_dir, 'generator.pth')
            if os.path.exists(generator_path):
                self.generator.load_state_dict(torch.load(generator_path, map_location=self.device))
                print(f"✅ Generator loaded from: {generator_path}")
            
            # Load discriminator
            discriminator_path = os.path.join(model_dir, 'discriminator.pth')
            if os.path.exists(discriminator_path):
                self.discriminator.load_state_dict(torch.load(discriminator_path, map_location=self.device))
                print(f"✅ Discriminator loaded from: {discriminator_path}")
            
            # Load configuration
            config_path = os.path.join(model_dir, 'config.json')
            if os.path.exists(config_path):
                with open(config_path, 'r') as f:
                    config = json.load(f)
                    self.g_losses = config.get('training_history', {}).get('g_losses', [])
                    self.d_losses = config.get('training_history', {}).get('d_losses', [])
                print(f"✅ Configuration loaded from: {config_path}")
                
        except Exception as e:
            print(f"❌ Error loading models: {e}")
    
    def cleanup(self):
        """Clean up resources"""
        if hasattr(self, 'generator'):
            del self.generator
        if hasattr(self, 'discriminator'):
            del self.discriminator
        print("🧹 Synthetic data generator cleaned up")

def main():
    """Main function to run the synthetic data generator"""
    print("🎨 AI Surveillance System - Synthetic Data Generator")
    print("=" * 60)
    
    # Initialize generator
    generator = SyntheticDataGenerator()
    
    # Check if pre-trained models exist
    models_dir = os.path.join(generator.output_dir, 'models')
    if os.path.exists(models_dir):
        print("🔄 Loading pre-trained models...")
        generator.load_models(models_dir)
    else:
        print("🔄 No pre-trained models found. Training new GAN...")
        
        # Check for training data
        training_data_dir = "training_data"
        if os.path.exists(training_data_dir):
            training_data = generator.preprocess_data(training_data_dir)
            if training_data is not None:
                generator.train_gan(training_data)
                generator.save_models()
            else:
                print("❌ Failed to preprocess training data")
        else:
            print("⚠️  No training data found. Creating sample data...")
            # Create dummy training data for demonstration
            dummy_data = torch.randn(100, 3, 128, 128) * 0.5
            generator.train_gan(dummy_data)
            generator.save_models()
    
    # Generate synthetic data
    print("\n🎬 Generating synthetic data...")
    
    # Generate synthetic video
    video_path = generator.generate_synthetic_video(num_frames=60, fps=30)
    
    # Generate anomaly scenarios
    scenario_paths = generator.generate_anomaly_scenarios(num_scenarios=5)
    
    print(f"\n✅ Generation complete!")
    print(f"📹 Synthetic video: {video_path}")
    print(f"🚨 Anomaly scenarios: {len(scenario_paths)}")
    
    # Cleanup
    generator.cleanup()

if __name__ == "__main__":
    main()
