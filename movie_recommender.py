import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import seaborn as sns

class MovieRecommenderKMeans:
    def __init__(self, n_clusters=5):
        self.n_clusters = n_clusters
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        self.scaler = StandardScaler()
        self.user_profiles = None
        self.user_clusters = None
        self.movies_df = None
        self.ratings_df = None
        
    def load_data(self):
        """Load the MovieLens dataset"""
        print("Loading data...")
        self.movies_df = pd.read_csv('data/movies.csv')
        self.ratings_df = pd.read_csv('data/ratings.csv')
        
        self.movies_df['genres_list'] = self.movies_df['genres'].str.split('|')
        
        # Get all unique genres
        all_genres = set()
        for genres in self.movies_df['genres_list'].dropna():
            all_genres.update(genres)
        self.genres = sorted(list(all_genres))
        
        print(f"Loaded {len(self.movies_df)} movies and {len(self.ratings_df)} ratings")
        print(f"Found {len(self.genres)} genres: {self.genres}")
        
    def create_user_profiles(self):
        """Create user profiles based on genre preferences"""
        print("Creating user profiles...")
        
        ratings_with_genres = self.ratings_df.merge(self.movies_df, on='movieId')
        
        user_genre_profiles = []
        user_ids = self.ratings_df['userId'].unique()
        
        for user_id in user_ids:
            user_ratings = ratings_with_genres[ratings_with_genres['userId'] == user_id]
            
            # Calculate average rating per genre for this user
            genre_scores = {}
            for genre in self.genres:
                genre_movies = user_ratings[user_ratings['genres_list'].apply(
                    lambda x: genre in x if isinstance(x, list) else False
                )]
                
                if len(genre_movies) > 0:
                    genre_scores[genre] = genre_movies['rating'].mean()
                else:
                    genre_scores[genre] = 0 
            
            user_genre_profiles.append([user_id] + [genre_scores[genre] for genre in self.genres])
        
        columns = ['userId'] + self.genres
        self.user_profiles = pd.DataFrame(user_genre_profiles, columns=columns)
        
        print(f"Created profiles for {len(self.user_profiles)} users across {len(self.genres)} genres")
        return self.user_profiles
    
    def cluster_users(self):
        """Cluster users based on their genre preferences"""
        print(f"Clustering users into {self.n_clusters} groups...")
        
        features = self.user_profiles[self.genres].values
        
        features_scaled = self.scaler.fit_transform(features)
        
        self.user_clusters = self.kmeans.fit_predict(features_scaled)
        
        self.user_profiles['cluster'] = self.user_clusters
        
        cluster_counts = pd.Series(self.user_clusters).value_counts().sort_index()
        print("Cluster distribution:")
        for cluster_id, count in cluster_counts.items():
            print(f"  Cluster {cluster_id}: {count} users")
            
        return self.user_clusters
    
    def analyze_clusters(self):
        """Analyze and visualize user clusters"""
        print("\nAnalyzing clusters...")
        
        cluster_profiles = self.user_profiles.groupby('cluster')[self.genres].mean()
        
        print("\nCluster characteristics (average genre ratings):")
        for cluster_id in range(self.n_clusters):
            print(f"\nCluster {cluster_id}:")
            cluster_data = cluster_profiles.loc[cluster_id]
            top_genres = cluster_data.nlargest(5)
            for genre, rating in top_genres.items():
                if rating > 0:
                    print(f"  {genre}: {rating:.2f}")
        
        return cluster_profiles
    
    def get_recommendations(self, user_id, n_recommendations=10):
        """Get movie recommendations for a specific user"""
        if user_id not in self.user_profiles['userId'].values:
            return f"User {user_id} not found in the dataset"
        
        user_cluster = self.user_profiles[self.user_profiles['userId'] == user_id]['cluster'].iloc[0]
        
        cluster_users = self.user_profiles[self.user_profiles['cluster'] == user_cluster]['userId'].tolist()
        
        cluster_ratings = self.ratings_df[self.ratings_df['userId'].isin(cluster_users)]
        
        user_movies = set(self.ratings_df[self.ratings_df['userId'] == user_id]['movieId'])
        
        other_cluster_users = [u for u in cluster_users if u != user_id]
        other_ratings = self.ratings_df[self.ratings_df['userId'].isin(other_cluster_users)]
        
        movie_scores = other_ratings.groupby('movieId').agg({
            'rating': ['mean', 'count']
        }).round(2)
        movie_scores.columns = ['avg_rating', 'rating_count']
        
        unseen_movies = movie_scores[~movie_scores.index.isin(user_movies)]
        unseen_movies = unseen_movies[unseen_movies['rating_count'] >= 2]  
        
        recommendations = unseen_movies.sort_values('avg_rating', ascending=False).head(n_recommendations)
        
        # Add movie titles
        recommendations = recommendations.merge(
            self.movies_df[['movieId', 'title', 'genres']], 
            left_index=True, 
            right_on='movieId'
        )
        
        return recommendations[['title', 'genres', 'avg_rating', 'rating_count']]
    
    def fit(self):
        """Train the recommendation model"""
        self.load_data()
        self.create_user_profiles()
        self.cluster_users()
        cluster_profiles = self.analyze_clusters()
        return cluster_profiles

if __name__ == "__main__":
    recommender = MovieRecommenderKMeans(n_clusters=5)
    
    print("Training K-means Movie Recommender...")
    cluster_profiles = recommender.fit()
    

    test_users = [1, 5, 10, 50, 100]
    
    print("\n" + "="*60)
    print("SAMPLE RECOMMENDATIONS")
    print("="*60)
    
    for user_id in test_users:
        print(f"\nRecommendations for User {user_id}:")
        print("-" * 40)
        
        recommendations = recommender.get_recommendations(user_id, n_recommendations=5)
        
        if isinstance(recommendations, str):
            print(recommendations)
        else:
            for idx, row in recommendations.iterrows():
                print(f"{row['title']}")
                print(f"  Genres: {row['genres']}")
                print(f"  Avg Rating: {row['avg_rating']:.1f} ({row['rating_count']} ratings)")
                print()
    
    print("\n" + "="*60)
    print("USER PREFERENCE ANALYSIS")
    print("="*60)
    
    for user_id in [1, 5]:
        print(f"\nUser {user_id}'s rating history:")
        user_ratings = recommender.ratings_df[recommender.ratings_df['userId'] == user_id]
        user_movies = user_ratings.merge(recommender.movies_df, on='movieId')
        
        # Show highest rated movies
        top_movies = user_movies.nlargest(5, 'rating')[['title', 'genres', 'rating']]
        print("Top rated movies:")
        for idx, row in top_movies.iterrows():
            print(f"  {row['title']} - {row['rating']:.1f} stars")
        
        user_cluster = recommender.user_profiles[recommender.user_profiles['userId'] == user_id]['cluster'].iloc[0]
        print(f"Assigned to Cluster: {user_cluster}")
        print()