from sklearn.linear_model import Perceptron
# sckit learn ek library h ikse under sare model h linear m or usme se perception ko import kiya h 
from sklearn.datasets import make_classification
# Scikit-Learn library.,Scikit-Learn ka module jo datasets provide karta hai.,Ek function hai jo artificial (dummy) classification dataset generate karta hai.
# Kyu use karte hain?
# Maan lo tumhare paas CSV file nahi hai.
# Tab testing aur learning ke liye fake dataset bana sakte ho.

from sklearn.model_selection import train_test_split
# Ek function hai jo dataset ko Training Data aur Testing Data me divide karta hai.


x,y=make_classification(n_samples=100,n_features=10,n_classes=2,random_state=42)
# random_state=Ye randomness ko fix karta hai.

x_train,x_test,y_train,y_test=train_test_split(x,y,random_state=42)

clf= Perceptron(
    max_iter=1000,
    # Maximum 1000 epochs tak training kar sakta hai.
    
    eta0=0.1,
    # Weight kitna update hoga.
    random_state=42,
    tol=1e-3,
#     tolernce=Agar model me improvement bahut kam reh jaye:
#         to training stop kar sakta hai.
# Matlab:
# "Ab aur seekhne layak kuch khaas nahi bacha."

    shuffle=True
    # Har epoch ke start me data shuffle hota hai.
)
# Ye model ki settings (hyperparameters) define kar raha hai.
# Abhi training nahi hui hai.
# Sirf model ban raha hai.


clf.fit(x_train,y_train)

accuracy = clf.score(x_test, y_test)
print(f"Accuracy: {accuracy:.2f}")