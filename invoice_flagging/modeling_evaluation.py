from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,classification_report,make_scorer,f1_score
from sklearn.model_selection import GridSearchCV

def train_random_forest(x_train,y_train):
    rf = RandomForestClassifier(random_state=42,n_jobs=-1)
    parm = {
        "n_estimators" : [100,200,300],
        "criterion" : ['gini', 'entropy'], 
        "max_depth" : [None,4,5,6],
        "min_samples_split" : [2,3,5],
        "min_samples_leaf" : [1,2,5]
    }

    score = make_scorer(f1_score)
    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=parm,
        scoring=score,
        cv=5,
        n_jobs=-1,
        verbose=0
    )
    grid_search.fit(x_train,y_train)
    return grid_search

def model_evaluation(model,x_test,y_test,model_name):
    pre = model.predict(x_test)
    acc = accuracy_score(y_test,pre)
    report = classification_report(y_test,pre)

    print(f"model: {model_name}")
    print(f"Acc: {acc}")
    print(f"Report: {report}")
    

