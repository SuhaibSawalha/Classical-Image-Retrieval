import numpy as np
import cv2
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
import pickle
from tqdm import tqdm
import matplotlib.pyplot as plt
from collections import defaultdict
import time
import functools

def timer(func):
    """Decorator to measure function execution time"""
    @functools.wraps(func)
    def wrapper_timer(*args, **kwargs):
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        end_time = time.perf_counter()
        run_time = end_time - start_time
        print(f"[TIMER] {func.__name__!r} completed in {run_time:.4f} seconds")
        return result
    return wrapper_timer

class ImageRetrievalSystem:
    def __init__(self, feature_type='combined', distance_metric='cosine'):
        self.feature_type = feature_type
        self.distance_metric = distance_metric
        self.features_db = {}
        self.image_paths = []
        self.feature_matrix = None
        
        # Initialize feature extractors
        if feature_type in ['sift', 'combined']:
            self.sift = cv2.SIFT_create(nfeatures=500)
        if feature_type in ['orb', 'combined']:
            self.orb = cv2.ORB_create(nfeatures=500)

    def preprocess_image(self, image_path, target_size=256):
        """
        Classical CV preprocessing:
        - Aspect-ratio preserving resize
        - Illumination normalization (LAB + CLAHE)
        - Noise reduction (edge-preserving)
        - Sharpening
        """

        # -------- Image Acquisition --------
        img = cv2.imread(str(image_path))
        if img is None:
            return None

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # -------- Resize (keep aspect ratio) --------
        h, w, _ = img.shape
        scale = target_size / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # Pad to square
        pad_w = target_size - new_w
        pad_h = target_size - new_h
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left
        img = cv2.copyMakeBorder(
            img, top, bottom, left, right,
            cv2.BORDER_CONSTANT, value=[0, 0, 0]
        )

        # -------- Illumination normalization --------
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)

        lab = cv2.merge((l, a, b))
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

        # -------- Noise reduction (edge-preserving) --------
        img = cv2.bilateralFilter(img, d=7, sigmaColor=50, sigmaSpace=50)

        # -------- Sharpening (unsharp mask) --------
        blur = cv2.GaussianBlur(img, (0, 0), sigmaX=1.0)
        img = cv2.addWeighted(img, 1.5, blur, -0.5, 0)

        return img
    
    def extract_color_histogram(self, img, bins=(8, 8, 8)):
        """Extract color histogram features from BGR image"""
        hist = cv2.calcHist([img], [0, 1, 2], None, bins, 
                           [0, 256, 0, 256, 0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        return hist
    
    def extract_sift_features(self, img):
        """Extract SIFT features and create BoW representation"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kp, des = self.sift.detectAndCompute(gray, None)
        
        if des is None or len(des) == 0:
            return np.zeros(128)
        
        # Use mean of all descriptors as feature vector
        feature = np.mean(des, axis=0)
        return feature
    
    def extract_orb_features(self, img):
        """Extract ORB features"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kp, des = self.orb.detectAndCompute(gray, None)
        
        if des is None or len(des) == 0:
            return np.zeros(32)
        
        # Use mean of all descriptors
        feature = np.mean(des.astype(np.float32), axis=0)
        return feature
    
    def extract_hog_features(self, img):
        """Extract HOG (Histogram of Oriented Gradients) features"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # HOG parameters
        win_size = (64, 64)
        block_size = (16, 16)
        block_stride = (8, 8)
        cell_size = (8, 8)
        nbins = 9
        
        gray_resized = cv2.resize(gray, win_size)
        hog = cv2.HOGDescriptor(win_size, block_size, block_stride, 
                                cell_size, nbins)
        features = hog.compute(gray_resized)
        return features.flatten()
    
    def extract_features(self, img):
        """Extract features based on specified type"""
        if self.feature_type == 'color':
            return self.extract_color_histogram(img)
        
        elif self.feature_type == 'sift':
            return self.extract_sift_features(img)
        
        elif self.feature_type == 'orb':
            return self.extract_orb_features(img)
        
        elif self.feature_type == 'hog':
            return self.extract_hog_features(img)
        
        elif self.feature_type == 'combined':
            # Combine multiple features
            color_feat = self.extract_color_histogram(img)
            sift_feat = self.extract_sift_features(img)
            hog_feat = self.extract_hog_features(img)
            
            # Normalize each feature type
            color_feat = color_feat / (np.linalg.norm(color_feat) + 1e-7)
            sift_feat = sift_feat / (np.linalg.norm(sift_feat) + 1e-7)
            hog_feat = hog_feat / (np.linalg.norm(hog_feat) + 1e-7)

            # Concatenate features
            combined = np.concatenate([0.2 * color_feat, 0.5 * sift_feat, 0.3 * hog_feat])
            return combined
    
    @timer
    def build_database(self, dataset_path, save_path='features_db.pkl'):
        """
        Build feature database from dataset
        
        Args:
            dataset_path: Path to Caltech-101 dataset
            save_path: Path to save feature database
        """
        print(f"Building feature database with {self.feature_type} features...")
        dataset_path = Path(dataset_path)
        
        # Get all image paths
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        for category_dir in dataset_path.iterdir():
            if category_dir.is_dir() and category_dir.name != 'BACKGROUND_Google':
                for img_file in category_dir.iterdir():
                    if img_file.suffix.lower() in image_extensions:
                        self.image_paths.append(img_file)
        
        print(f"Found {len(self.image_paths)} images")
        
        # Extract features for all images
        features_list = []
        valid_paths = []
        
        for img_path in tqdm(self.image_paths, desc="Extracting features"):
            img = self.preprocess_image(img_path)
            if img is not None:
                features = self.extract_features(img)
                features_list.append(features)
                valid_paths.append(img_path)
                self.features_db[str(img_path)] = features
        
        self.image_paths = valid_paths
        self.feature_matrix = np.array(features_list)
        
        # Save database
        database = {
            'features_db': self.features_db,
            'image_paths': self.image_paths,
            'feature_matrix': self.feature_matrix,
            'feature_type': self.feature_type,
            'distance_metric': self.distance_metric
        }
        
        with open(save_path, 'wb') as f:
            pickle.dump(database, f)
        
        print(f"Database saved to {save_path}")
        print(f"Feature dimension: {self.feature_matrix.shape[1]}")
    
    @timer
    def load_database(self, db_path='features_db.pkl'):
        """Load pre-computed feature database"""
        print(f"Loading feature database from {db_path}...")
        with open(db_path, 'rb') as f:
            database = pickle.load(f)
        
        self.features_db = database['features_db']
        self.image_paths = database['image_paths']
        self.feature_matrix = database['feature_matrix']
        
        print(f"Loaded {len(self.image_paths)} images")
        print(f"Feature dimension: {self.feature_matrix.shape[1]}")
    
    def compute_similarity(self, query_features):
        """Compute similarity between query and database"""
        query_features = query_features.reshape(1, -1)
        
        if self.distance_metric == 'cosine':
            similarities = cosine_similarity(query_features, self.feature_matrix)[0]
            # Higher cosine similarity = more similar
            return similarities
        else:  # euclidean
            distances = euclidean_distances(query_features, self.feature_matrix)[0]
            # Lower distance = more similar, so negate
            return -distances
    
    @timer
    def retrieve(self, query_image_path, k=10):
        """
        Retrieve top-k similar images
        
        Args:
            query_image_path: Path to query image
            k: Number of results to return
            
        Returns:
            List of (image_path, similarity_score) tuples
        """
        # Extract features from query
        img = self.preprocess_image(query_image_path)
        if img is None:
            print(f"Error: Could not load query image {query_image_path}")
            return []
        
        query_features = self.extract_features(img)
        
        # Compute similarities
        similarities = self.compute_similarity(query_features)
        
        # Get top-k indices
        top_k_indices = np.argsort(similarities)[::-1][:k]
        
        # Return results
        results = [(self.image_paths[idx], similarities[idx]) 
                   for idx in top_k_indices]
        
        return results

    @timer
    def visualize_results(self, query_image_path, results, save_path=None):
        """
        Visualize query and retrieved images in 3 rows:
        Row 1: Query (Middle)
        Row 2: Results 1-5
        Row 3: Results 6-10
        """
        # Create a 3x5 grid
        fig = plt.figure(figsize=(15, 12))
        gs = fig.add_gridspec(3, 5)
        
        # --- Row 1: Query Image (Center) ---
        # We place it in the middle column of the first row
        ax_query = fig.add_subplot(gs[0, 2])
        query_img = cv2.imread(str(query_image_path))
        query_img = cv2.cvtColor(query_img, cv2.COLOR_BGR2RGB)
        
        # Get class name from folder name
        query_class = Path(query_image_path).parent.name
        
        ax_query.imshow(query_img)
        ax_query.set_title(f'QUERY IMAGE\n', 
                           fontsize=12, fontweight='bold', color='blue')
        ax_query.axis('off')

        # --- Rows 2 & 3: Results ---
        for idx, (img_path, score) in enumerate(results):
            # Determine row (1 or 2) and column (0-4)
            row = (idx // 5) + 1
            col = idx % 5
            
            if row > 2: break # Only show up to 10 results (2 rows of 5)
            
            ax = fig.add_subplot(gs[row, col])
            
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Get class name from folder name
            true_class = Path(img_path).parent.name
            
            ax.imshow(img)
            ax.set_title(f'Rank {idx+1}\nClass: {true_class}\nScore: {score:.3f}', 
                         fontsize=10)
            ax.axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")
        
        plt.show()

class RetrievalEvaluator:
    def __init__(self, retrieval_system, dataset_path):
        self.retrieval_system = retrieval_system
        self.dataset_path = Path(dataset_path)
        self.ground_truth = self._build_ground_truth()

    def _build_ground_truth(self):
        """
        Ground truth:
        All images from the same category (folder) are relevant,
        excluding the query image itself.
        """
        category_to_images = defaultdict(list)

        for img_path in self.retrieval_system.image_paths:
            category_to_images[img_path.parent.name].append(str(img_path))

        ground_truth = {}
        for img_path in self.retrieval_system.image_paths:
            img_str = str(img_path)
            category = img_path.parent.name
            ground_truth[img_str] = set(category_to_images[category]) - {img_str}

        return ground_truth

    def precision_at_k(self, retrieved, relevant, k):
        """Precision@K"""
        if k == 0:
            return 0.0
        retrieved_k = retrieved[:k]
        denom = min(k, len(retrieved_k))
        if denom == 0:
            return 0.0
        relevant_retrieved = sum(1 for r in retrieved_k if r in relevant)
        return relevant_retrieved / denom

    def recall_at_k(self, retrieved, relevant, k):
        """Recall@K"""
        if len(relevant) == 0:
            return 0.0
        retrieved_k = retrieved[:k]
        relevant_retrieved = sum(1 for r in retrieved_k if r in relevant)
        return relevant_retrieved / len(relevant)

    def average_precision(self, retrieved, relevant):
        """
        Average Precision (AP) for a single query.
        Computed over the FULL ranking.
        """
        if len(relevant) == 0:
            return 0.0

        score = 0.0
        num_relevant = 0

        for i, img in enumerate(retrieved, start=1):
            if img in relevant:
                num_relevant += 1
                score += num_relevant / i

        return score / len(relevant)

    def evaluate(self, n_queries=100, k_values=(1, 5, 10, 20)):
        print(f"\nEvaluating retrieval system on {n_queries} queries...")

        all_images = self.retrieval_system.image_paths
        n_queries = min(n_queries, len(all_images))

        query_images = np.random.choice(all_images, n_queries, replace=False)

        precisions = {k: [] for k in k_values}
        recalls = {k: [] for k in k_values}
        aps = []
        retrieval_times = []

        # Full database size for correct AP
        full_k = len(all_images)

        for query_path in tqdm(query_images, desc="Evaluating"):
            start_time = time.time()

            results = self.retrieval_system.retrieve(query_path, k=full_k)

            retrieval_times.append(time.time() - start_time)

            # Exclude query image from ranking
            retrieved_paths = [
                str(r[0]) for r in results
                if str(r[0]) != str(query_path)
            ]

            relevant_paths = self.ground_truth[str(query_path)]

            # Precision / Recall @ K
            for k in k_values:
                precisions[k].append(
                    self.precision_at_k(retrieved_paths, relevant_paths, k)
                )
                recalls[k].append(
                    self.recall_at_k(retrieved_paths, relevant_paths, k)
                )

            # AP (full ranking)
            aps.append(
                self.average_precision(retrieved_paths, relevant_paths)
            )

        results = {
            "mAP": float(np.mean(aps)),
            "mean_retrieval_time": float(np.mean(retrieval_times))
        }

        for k in k_values:
            results[f"P@{k}"] = float(np.mean(precisions[k]))
            results[f"R@{k}"] = float(np.mean(recalls[k]))

        print("\n" + "=" * 50)
        print("EVALUATION RESULTS")
        print("=" * 50)
        print(f"Feature Type: {self.retrieval_system.feature_type}")
        print(f"Distance Metric: {self.retrieval_system.distance_metric}")
        print(f"\nmAP: {results['mAP']:.4f}")
        print(f"Mean Retrieval Time: {results['mean_retrieval_time'] * 1000:.2f} ms")

        print("\nPrecision@K:")
        for k in k_values:
            print(f"  P@{k}: {results[f'P@{k}']:.4f}")

        print("\nRecall@K:")
        for k in k_values:
            print(f"  R@{k}: {results[f'R@{k}']:.4f}")

        print("=" * 50)

        return results


if __name__ == "__main__":
    # Configuration
    DATASET_PATH = "/Users/suhaibsawalha/Documents/CV_Project#1/caltech-101"
    FEATURE_TYPE = 'combined'  # Options: 'color', 'sift', 'orb', 'hog', 'combined'
    DISTANCE_METRIC = 'cosine'  # Options: 'cosine', 'euclidean'
    
    # Initialize retrieval system
    retrieval_system = ImageRetrievalSystem(
        feature_type=FEATURE_TYPE,
        distance_metric=DISTANCE_METRIC
    )
    
    # Build database (run once)
    retrieval_system.build_database(DATASET_PATH, 'features_db.pkl')
    
    # Or load existing database
    retrieval_system.load_database('features_db.pkl')
    
    # Query example
    query_image = "/Users/suhaibsawalha/Documents/CV_Project#1/queries/laptop2.png"
    results = retrieval_system.retrieve(query_image, k=10)
    
    # # Visualize results
    retrieval_system.visualize_results(query_image, results, 
                                      save_path='retrieval_results.png')
    
    # Evaluate system
    evaluator = RetrievalEvaluator(retrieval_system, DATASET_PATH)
    eval_results = evaluator.evaluate(n_queries=100, k_values=[1, 5, 10, 20])