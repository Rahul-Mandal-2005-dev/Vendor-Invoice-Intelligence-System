import joblib
from pathlib import Path
from data_preprocessing import load_vendor_invoice_data,prepare_feature,split_data
from model_evaluation import (train_linear_regression,train_decision_tree_reggressor,train_random_forest_regressor,evaluate_model)

def main():

    df_path = r"C:\Users\gajad\Documents\Vendor Invoice Intelligence System\data\inventory.db"
    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)

    # load dataf
    df = load_vendor_invoice_data(df_path)
    # prepare data
    x,y = prepare_feature(df)
    # split data
    x_train,x_test,y_train,y_test = split_data(x,y)

    # train model 
    lr_model = train_linear_regression(x_train,y_train)
    dt_model = train_decision_tree_reggressor(x_train,y_train)
    rf_model = train_random_forest_regressor(x_train,y_train)

    # evaluate model 
    result = []
    result.append(evaluate_model(lr_model,x_test,y_test,"Linear Regression"))    
    result.append(evaluate_model(dt_model,x_test,y_test,"Decision Tree Regressor"))    
    result.append(evaluate_model(rf_model,x_test,y_test,"Random Forest Regressor"))    

    # Select best model
    best_model_info = min(result,key=lambda x:x["mae"])
    best_model_name = best_model_info["model_name"]
    
    best_model = {
        "Linear Regression":lr_model,
        "Decision Tree Regressor":dt_model,
        "Random Forest Regressor":rf_model
    }[best_model_name]
    
    # Save model
    model_path = model_dir/"predict_freight_model.pkl"
    joblib.dump(best_model,model_path)

    print("\nModel Saved: ",best_model_name)
    print("Model Path: ",model_path)

if __name__ == "__main__":
    main()
    
    
    
    