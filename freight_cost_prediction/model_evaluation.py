from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error,mean_absolute_error,r2_score

def train_linear_regression(x_train,y_train):
    model = LinearRegression()
    model.fit(x_train,y_train)
    return model
    
def train_decision_tree_reggressor(x_train,y_train,max_depth=5):
    model = DecisionTreeRegressor(max_depth=max_depth,random_state=42)
    model.fit(x_train,y_train)
    return model
    
def train_random_forest_regressor(x_train,y_train,max_depth=6):
    model = RandomForestRegressor(max_depth=max_depth,random_state=42)
    model.fit(x_train,y_train)
    return model

def evaluate_model(model,x_test,y_test,model_name):
    pred = model.predict(x_test)

    mae = mean_absolute_error(y_test,pred)
    rmse = root_mean_squared_error(y_test,pred)
    r2 = r2_score(y_test,pred)*100

    print(f"{model_name}: ")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2: {r2:.2f}%\n")

    return {
        "model_name":model_name,
        "mae":mae,
        "rmse":rmse,
        "r2":r2
    }