from movie_recommender import MovieRecommenderKMeans

def main():
    print("K-means Movie Recommendation System")
    print("=" * 50)
    
    print("Loading and training the model...")
    recommender = MovieRecommenderKMeans(n_clusters=5)
    recommender.fit()
    
    print("\n Model trained successfully!")
    print(f"Dataset: {len(recommender.movies_df)} movies, {len(recommender.ratings_df)} ratings")
    print(f"Users clustered into {recommender.n_clusters} groups")
    
    while True:
        print("\n" + "-" * 50)
        print("Options:")
        print("1. Get recommendations for a user")
        print("2. Show user's rating history")
        print("3. Show cluster analysis")
        print("4. Exit")
        
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice == '1':
            try:
                user_id = int(input("Enter User ID (1-610): "))
                n_recs = int(input("Number of recommendations (default 10): ") or "10")
                
                print(f"\nTop {n_recs} recommendations for User {user_id}:")
                print("-" * 40)
                
                recommendations = recommender.get_recommendations(user_id, n_recs)
                
                if isinstance(recommendations, str):
                    print(f" {recommendations}")
                else:
                    for i, (_, row) in enumerate(recommendations.iterrows(), 1):
                        print(f"{i}. {row['title']}")
                        print(f" Genres: {row['genres']}")
                        print(f" Rating: {row['avg_rating']:.1f}/5.0 ({row['rating_count']} reviews)")
                        print()
                        
            except ValueError:
                print("Please enter valid numbers")
                
        elif choice == '2':
            try:
                user_id = int(input("Enter User ID (1-610): "))
                
                if user_id not in recommender.user_profiles['userId'].values:
                    print(f"User {user_id} not found")
                    continue
                
                print(f"\n User {user_id}'s Rating History:")
                print("-" * 40)
                
                user_ratings = recommender.ratings_df[recommender.ratings_df['userId'] == user_id]
                user_movies = user_ratings.merge(recommender.movies_df, on='movieId')
                
                # Show statistics
                print(f"Total movies rated: {len(user_movies)}")
                print(f"Average rating: {user_movies['rating'].mean():.1f}")
                print(f"Rating range: {user_movies['rating'].min():.1f} - {user_movies['rating'].max():.1f}")
                
                # Show top rated movies
                print(f"\n Top 10 rated movies:")
                top_movies = user_movies.nlargest(10, 'rating')[['title', 'genres', 'rating']]
                for i, (_, row) in enumerate(top_movies.iterrows(), 1):
                    print(f"{i}. {row['title']} - ⭐ {row['rating']:.1f}")
                
                # Show cluster
                user_cluster = recommender.user_profiles[recommender.user_profiles['userId'] == user_id]['cluster'].iloc[0]
                print(f"\n Assigned to Cluster: {user_cluster}")
                
            except ValueError:
                print("Please enter a valid user ID")
                
        elif choice == '3':
            print("\n Cluster Analysis:")
            print("-" * 40)
            
            cluster_profiles = recommender.user_profiles.groupby('cluster')[recommender.genres].mean()
            
            for cluster_id in range(recommender.n_clusters):
                cluster_size = len(recommender.user_profiles[recommender.user_profiles['cluster'] == cluster_id])
                print(f"\n Cluster {cluster_id} ({cluster_size} users):")
                
                cluster_data = cluster_profiles.loc[cluster_id]
                top_genres = cluster_data.nlargest(3)
                
                for genre, rating in top_genres.items():
                    if rating > 0:
                        print(f"   • {genre}: {rating:.2f}")
                        
        elif choice == '4':
            print("\n Thanks for using the Movie Recommender!")
            break
            
        else:
            print("Invalid choice. Please enter 1-4.")

if __name__ == "__main__":
    main()