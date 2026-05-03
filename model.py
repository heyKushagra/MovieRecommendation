"""
Movie Recommendation Engine
Uses TF-IDF Vectorization and Cosine Similarity to recommend similar movies.
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── Curated Movie Dataset ─────────────────────────────────────────────────────
MOVIES_DATA = [
    {"title": "The Dark Knight", "year": 2008, "genres": "Action Crime Drama Thriller", "director": "Christopher Nolan", "cast": "Christian Bale Heath Ledger Aaron Eckhart", "rating": 9.0, "overview": "When the menace known as the Joker wreaks havoc and chaos on the people of Gotham, Batman must accept one of the greatest psychological and physical tests of his ability to fight injustice."},
    {"title": "Inception", "year": 2010, "genres": "Action Sci-Fi Thriller", "director": "Christopher Nolan", "cast": "Leonardo DiCaprio Joseph Gordon-Levitt Elliot Page", "rating": 8.8, "overview": "A thief who steals corporate secrets through the use of dream-sharing technology is given the inverse task of planting an idea into the mind of a CEO."},
    {"title": "Interstellar", "year": 2014, "genres": "Adventure Drama Sci-Fi", "director": "Christopher Nolan", "cast": "Matthew McConaughey Anne Hathaway Jessica Chastain", "rating": 8.7, "overview": "A team of explorers travel through a wormhole in space in an attempt to ensure humanity's survival as Earth becomes uninhabitable."},
    {"title": "The Shawshank Redemption", "year": 1994, "genres": "Drama", "director": "Frank Darabont", "cast": "Tim Robbins Morgan Freeman Bob Gunton", "rating": 9.3, "overview": "Two imprisoned men bond over a number of years, finding solace and eventual redemption through acts of common decency."},
    {"title": "Pulp Fiction", "year": 1994, "genres": "Crime Drama", "director": "Quentin Tarantino", "cast": "John Travolta Uma Thurman Samuel L. Jackson", "rating": 8.9, "overview": "The lives of two mob hitmen, a boxer, a gangster and his wife, and a pair of diner bandits intertwine in four tales of violence and redemption."},
    {"title": "The Godfather", "year": 1972, "genres": "Crime Drama", "director": "Francis Ford Coppola", "cast": "Marlon Brando Al Pacino James Caan", "rating": 9.2, "overview": "The aging patriarch of an organized crime dynasty transfers control of his clandestine empire to his reluctant youngest son."},
    {"title": "The Matrix", "year": 1999, "genres": "Action Sci-Fi", "director": "Lana Wachowski", "cast": "Keanu Reeves Laurence Fishburne Carrie-Anne Moss", "rating": 8.7, "overview": "A computer hacker learns from mysterious rebels about the true nature of his reality and his role in the war against its controllers."},
    {"title": "Fight Club", "year": 1999, "genres": "Drama Thriller", "director": "David Fincher", "cast": "Brad Pitt Edward Norton Helena Bonham Carter", "rating": 8.8, "overview": "An insomniac office worker and a devil-may-care soap maker form an underground fight club that evolves into much more."},
    {"title": "Forrest Gump", "year": 1994, "genres": "Drama Romance Comedy", "director": "Robert Zemeckis", "cast": "Tom Hanks Robin Wright Gary Sinise", "rating": 8.8, "overview": "The presidencies of Kennedy and Johnson, the Vietnam War, the Watergate scandal and other historical events unfold from the perspective of an Alabama man."},
    {"title": "The Lord of the Rings: The Fellowship of the Ring", "year": 2001, "genres": "Adventure Drama Fantasy", "director": "Peter Jackson", "cast": "Elijah Wood Ian McKellen Orlando Bloom", "rating": 8.8, "overview": "A meek Hobbit from the Shire and eight companions set out on a journey to destroy the powerful One Ring and save Middle-earth."},
    {"title": "The Lord of the Rings: The Return of the King", "year": 2003, "genres": "Adventure Drama Fantasy", "director": "Peter Jackson", "cast": "Elijah Wood Viggo Mortensen Ian McKellen", "rating": 9.0, "overview": "Gandalf and Aragorn lead the World of Men against Sauron's army to draw his gaze from Frodo and Sam as they approach Mount Doom with the One Ring."},
    {"title": "Star Wars: A New Hope", "year": 1977, "genres": "Action Adventure Fantasy Sci-Fi", "director": "George Lucas", "cast": "Mark Hamill Harrison Ford Carrie Fisher", "rating": 8.6, "overview": "Luke Skywalker joins forces with a Jedi Knight, a cocky pilot, a Wookiee and two droids to save the galaxy from the Empire's world-destroying battle station."},
    {"title": "The Avengers", "year": 2012, "genres": "Action Adventure Sci-Fi", "director": "Joss Whedon", "cast": "Robert Downey Jr. Chris Evans Scarlett Johansson", "rating": 8.0, "overview": "Earth's mightiest heroes must come together and learn to fight as a team to stop the mischievous Loki and his alien army from enslaving humanity."},
    {"title": "Avengers: Endgame", "year": 2019, "genres": "Action Adventure Drama Sci-Fi", "director": "Anthony Russo", "cast": "Robert Downey Jr. Chris Evans Mark Ruffalo", "rating": 8.4, "overview": "After the devastating events of Infinity War, the Avengers assemble once more to reverse Thanos' actions and restore balance to the universe."},
    {"title": "Spider-Man: Into the Spider-Verse", "year": 2018, "genres": "Animation Action Adventure Sci-Fi", "director": "Bob Persichetti", "cast": "Shameik Moore Jake Johnson Hailee Steinfeld", "rating": 8.4, "overview": "Teen Miles Morales becomes the Spider-Man of his reality, crossing his path with five counterparts from other dimensions to stop a threat for all realities."},
    {"title": "Titanic", "year": 1997, "genres": "Drama Romance", "director": "James Cameron", "cast": "Leonardo DiCaprio Kate Winslet Billy Zane", "rating": 7.9, "overview": "A seventeen-year-old aristocrat falls in love with a kind but poor artist aboard the luxurious, ill-fated R.M.S. Titanic."},
    {"title": "The Lion King", "year": 1994, "genres": "Animation Adventure Drama Musical", "director": "Roger Allers", "cast": "Matthew Broderick Jeremy Irons James Earl Jones", "rating": 8.5, "overview": "Lion prince Simba and his father are targeted by his bitter uncle, who wants to ascend the throne himself."},
    {"title": "Gladiator", "year": 2000, "genres": "Action Adventure Drama", "director": "Ridley Scott", "cast": "Russell Crowe Joaquin Phoenix Connie Nielsen", "rating": 8.5, "overview": "A former Roman General sets out to exact vengeance against the corrupt emperor who murdered his family and sent him into slavery."},
    {"title": "The Departed", "year": 2006, "genres": "Crime Drama Thriller", "director": "Martin Scorsese", "cast": "Leonardo DiCaprio Matt Damon Jack Nicholson", "rating": 8.5, "overview": "An undercover cop and a mole in the police attempt to identify each other while infiltrating an Irish gang in South Boston."},
    {"title": "Django Unchained", "year": 2012, "genres": "Drama Western", "director": "Quentin Tarantino", "cast": "Jamie Foxx Christoph Waltz Leonardo DiCaprio", "rating": 8.4, "overview": "With the help of a German bounty-hunter, a freed slave sets out to rescue his wife from a brutal plantation owner in Mississippi."},
    {"title": "The Prestige", "year": 2006, "genres": "Drama Mystery Thriller", "director": "Christopher Nolan", "cast": "Christian Bale Hugh Jackman Scarlett Johansson", "rating": 8.5, "overview": "After a tragic accident, two stage magicians in 1890s London engage in a battle to create the ultimate illusion while sacrificing everything they have."},
    {"title": "Whiplash", "year": 2014, "genres": "Drama Music", "director": "Damien Chazelle", "cast": "Miles Teller J.K. Simmons Melissa Benoist", "rating": 8.5, "overview": "A promising young drummer enrolls at a cut-throat music conservatory where his dreams of greatness are mentored by an instructor who will stop at nothing."},
    {"title": "The Social Network", "year": 2010, "genres": "Biography Drama", "director": "David Fincher", "cast": "Jesse Eisenberg Andrew Garfield Justin Timberlake", "rating": 7.8, "overview": "As Harvard student Mark Zuckerberg creates the social networking site that would become known as Facebook, he is sued by the twins who claimed he stole their idea."},
    {"title": "Joker", "year": 2019, "genres": "Crime Drama Thriller", "director": "Todd Phillips", "cast": "Joaquin Phoenix Robert De Niro Zazie Beetz", "rating": 8.4, "overview": "In Gotham City, mentally troubled comedian Arthur Fleck is disregarded and mistreated by society. He then embarks on a downward spiral of revolution and bloody crime."},
    {"title": "Parasite", "year": 2019, "genres": "Comedy Drama Thriller", "director": "Bong Joon-ho", "cast": "Kang-ho Song Sun-kyun Lee Yeo-jeong Jo", "rating": 8.5, "overview": "Greed and class discrimination threaten the newly formed symbiotic relationship between the wealthy Park family and the destitute Kim clan."},
    {"title": "Get Out", "year": 2017, "genres": "Horror Mystery Thriller", "director": "Jordan Peele", "cast": "Daniel Kaluuya Allison Williams Bradley Whitford", "rating": 7.7, "overview": "A young African-American visits his white girlfriend's parents for the weekend, where his simmering uneasiness about their reception of him eventually reaches a boiling point."},
    {"title": "Mad Max: Fury Road", "year": 2015, "genres": "Action Adventure Sci-Fi", "director": "George Miller", "cast": "Tom Hardy Charlize Theron Nicholas Hoult", "rating": 8.1, "overview": "In a post-apocalyptic wasteland, a woman rebels against a tyrannical ruler in search for her homeland with the aid of a group of female prisoners and a lone drifter."},
    {"title": "The Wolf of Wall Street", "year": 2013, "genres": "Biography Comedy Crime Drama", "director": "Martin Scorsese", "cast": "Leonardo DiCaprio Jonah Hill Margot Robbie", "rating": 8.2, "overview": "Based on the true story of Jordan Belfort, from his rise to a wealthy stock-broker living the high life to his fall involving crime, corruption and the federal government."},
    {"title": "Shutter Island", "year": 2010, "genres": "Mystery Thriller", "director": "Martin Scorsese", "cast": "Leonardo DiCaprio Mark Ruffalo Ben Kingsley", "rating": 8.2, "overview": "In 1954, a U.S. Marshal investigates the disappearance of a murderer who escaped from a hospital for the criminally insane on a remote island."},
    {"title": "Oppenheimer", "year": 2023, "genres": "Biography Drama History", "director": "Christopher Nolan", "cast": "Cillian Murphy Emily Blunt Matt Damon", "rating": 8.5, "overview": "The story of American scientist J. Robert Oppenheimer and his role in the development of the atomic bomb during World War II."},
    {"title": "Dune", "year": 2021, "genres": "Action Adventure Drama Sci-Fi", "director": "Denis Villeneuve", "cast": "Timothee Chalamet Rebecca Ferguson Zendaya", "rating": 8.0, "overview": "A noble family becomes embroiled in a war for control over the galaxy's most valuable asset while its heir becomes troubled by visions of a dark future."},
    {"title": "Blade Runner 2049", "year": 2017, "genres": "Action Drama Sci-Fi Mystery", "director": "Denis Villeneuve", "cast": "Ryan Gosling Harrison Ford Ana de Armas", "rating": 8.0, "overview": "Young Blade Runner K's discovery of a long-buried secret leads him to track down former Blade Runner Rick Deckard, who's been missing for thirty years."},
    {"title": "John Wick", "year": 2014, "genres": "Action Crime Thriller", "director": "Chad Stahelski", "cast": "Keanu Reeves Michael Nyqvist Alfie Allen", "rating": 7.4, "overview": "An ex-hit-man comes out of retirement to track down the gangsters that killed his dog and took his car."},
    {"title": "La La Land", "year": 2016, "genres": "Comedy Drama Musical Romance", "director": "Damien Chazelle", "cast": "Ryan Gosling Emma Stone John Legend", "rating": 8.0, "overview": "While navigating their careers in Los Angeles, a pianist and an actress fall in love while attempting to reconcile their aspirations for the future."},
    {"title": "Coco", "year": 2017, "genres": "Animation Adventure Comedy Family Fantasy", "director": "Lee Unkrich", "cast": "Anthony Gonzalez Gael Garcia Bernal Benjamin Bratt", "rating": 8.4, "overview": "Aspiring musician Miguel, confronted with his family's ancestral ban on music, enters the Land of the Dead to find his great-great-grandfather, a legendary singer."},
    {"title": "Inside Out", "year": 2015, "genres": "Animation Adventure Comedy Drama Family", "director": "Pete Docter", "cast": "Amy Poehler Phyllis Smith Bill Hader", "rating": 8.1, "overview": "After young Riley is uprooted from her Midwest life and moved to San Francisco, her emotions - Joy, Fear, Anger, Disgust and Sadness - conflict on how best to navigate a new city."},
    {"title": "The Grand Budapest Hotel", "year": 2014, "genres": "Adventure Comedy Crime Drama", "director": "Wes Anderson", "cast": "Ralph Fiennes F. Murray Abraham Mathieu Amalric", "rating": 8.1, "overview": "A writer encounters the owner of an aging high-class hotel, who tells him of his early years serving as a lobby boy in the hotel's glorious years under an exceptional concierge."},
    {"title": "Goodfellas", "year": 1990, "genres": "Biography Crime Drama", "director": "Martin Scorsese", "cast": "Robert De Niro Ray Liotta Joe Pesci", "rating": 8.7, "overview": "The story of Henry Hill and his life in the mob, covering his relationship with his wife Karen Hill and his mob partners."},
    {"title": "Schindler's List", "year": 1993, "genres": "Biography Drama History", "director": "Steven Spielberg", "cast": "Liam Neeson Ralph Fiennes Ben Kingsley", "rating": 9.0, "overview": "In German-occupied Poland during World War II, industrialist Oskar Schindler gradually becomes concerned for his Jewish workforce after witnessing their persecution by the Nazis."},
    {"title": "Saving Private Ryan", "year": 1998, "genres": "Drama War", "director": "Steven Spielberg", "cast": "Tom Hanks Matt Damon Tom Sizemore", "rating": 8.6, "overview": "Following the Normandy Landings, a group of U.S. soldiers go behind enemy lines to retrieve a paratrooper whose brothers have been killed in action."},
    {"title": "Jurassic Park", "year": 1993, "genres": "Action Adventure Sci-Fi", "director": "Steven Spielberg", "cast": "Sam Neill Laura Dern Jeff Goldblum", "rating": 8.2, "overview": "A pragmatic paleontologist touring an almost complete theme park on an island is tasked with protecting a couple of kids after a power failure causes the park's cloned dinosaurs to run loose."},
    {"title": "The Silence of the Lambs", "year": 1991, "genres": "Crime Drama Thriller Horror", "director": "Jonathan Demme", "cast": "Jodie Foster Anthony Hopkins Lawrence A. Bonney", "rating": 8.6, "overview": "A young F.B.I. cadet must receive the help of an incarcerated and manipulative cannibal killer to help catch another serial killer who skins his victims."},
    {"title": "Eternal Sunshine of the Spotless Mind", "year": 2004, "genres": "Drama Romance Sci-Fi", "director": "Michel Gondry", "cast": "Jim Carrey Kate Winslet Tom Wilkinson", "rating": 8.3, "overview": "When their relationship turns sour, a couple undergoes a medical procedure to have each other erased from their memories forever."},
    {"title": "The Truman Show", "year": 1998, "genres": "Comedy Drama", "director": "Peter Weir", "cast": "Jim Carrey Ed Harris Laura Linney", "rating": 8.2, "overview": "An insurance salesman discovers his whole life is actually a reality TV show and begins to question everything around him."},
    {"title": "No Country for Old Men", "year": 2007, "genres": "Crime Drama Thriller", "director": "Ethan Coen", "cast": "Tommy Lee Jones Javier Bardem Josh Brolin", "rating": 8.2, "overview": "Violence and mayhem ensue after a hunter stumbles upon a drug deal gone wrong and more than two million dollars in cash near the Rio Grande."},
    {"title": "Gone Girl", "year": 2014, "genres": "Drama Mystery Thriller", "director": "David Fincher", "cast": "Ben Affleck Rosamund Pike Neil Patrick Harris", "rating": 8.1, "overview": "With his wife's disappearance having become the focus of an intense media circus, a man sees the spotlight turned on him when it's suspected that he may not be innocent."},
    {"title": "Everything Everywhere All at Once", "year": 2022, "genres": "Action Adventure Comedy Drama Fantasy Sci-Fi", "director": "Daniel Kwan", "cast": "Michelle Yeoh Stephanie Hsu Ke Huy Quan", "rating": 8.0, "overview": "A middle-aged Chinese immigrant is swept up into an insane adventure in which she alone can save existence by exploring other universes and connecting with the lives she could have led."},
    {"title": "The Batman", "year": 2022, "genres": "Action Crime Drama Mystery", "director": "Matt Reeves", "cast": "Robert Pattinson Zoe Kravitz Jeffrey Wright", "rating": 7.8, "overview": "When a sadistic serial killer begins murdering key political figures in Gotham, Batman is forced to investigate the city's hidden corruption and question his family's involvement."},
    {"title": "Top Gun: Maverick", "year": 2022, "genres": "Action Drama", "director": "Joseph Kosinski", "cast": "Tom Cruise Jennifer Connelly Miles Teller", "rating": 8.3, "overview": "After thirty years, Maverick is still pushing the envelope as a top naval aviator, but must confront ghosts of his past when he leads TOP GUN's elite graduates on a mission."},
    {"title": "Spirited Away", "year": 2001, "genres": "Animation Adventure Family Fantasy Mystery", "director": "Hayao Miyazaki", "cast": "Daveigh Chase Suzanne Pleshette Miyu Irino", "rating": 8.6, "overview": "During her family's move to the suburbs, a sullen 10-year-old girl wanders into a world ruled by gods, witches and spirits, and where humans are changed into beasts."},
]


def build_model():
    """Build the TF-IDF model and return the dataframe, similarity matrix, and vectorizer."""
    df = pd.DataFrame(MOVIES_DATA)

    # Combine features into a single text column for TF-IDF
    df["combined_features"] = (
        df["genres"] + " " +
        df["director"] + " " +
        df["cast"] + " " +
        df["overview"]
    )

    # Create TF-IDF matrix
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(df["combined_features"])

    # Compute cosine similarity
    similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)

    return df, similarity_matrix


def get_recommendations(title, df, similarity_matrix, n=10):
    """
    Get top-n movie recommendations for a given movie title.
    Returns a list of dicts with movie info and similarity score.
    """
    idx = df[df["title"] == title].index[0]
    sim_scores = list(enumerate(similarity_matrix[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Skip the first one (itself)
    sim_scores = sim_scores[1 : n + 1]

    recommendations = []
    for i, score in sim_scores:
        movie = df.iloc[i].to_dict()
        movie["similarity"] = round(score * 100, 1)
        recommendations.append(movie)

    return recommendations


def get_movie_details(title, df):
    """Get full details for a single movie."""
    row = df[df["title"] == title].iloc[0]
    return row.to_dict()
