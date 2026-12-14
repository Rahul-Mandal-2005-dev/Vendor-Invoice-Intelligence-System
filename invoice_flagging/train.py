from data_preprocessing import load_invoice, split_data,scale_feature, apply_label
from modeling_evaluation import train_random_forest,model_evaluation
import joblib

FEATURE = ["invoice_quantity","invoice_dollars","Freight","total_item_quantity","total_item_dollars"]
TARGET = "flag_invoice"

def main():
    # load database
    df = load_invoice()
    df = apply_label(df)

    # prepare data
    x_train,x_test,y_train,y_test = split_data(df,FEATURE,TARGET)
    x_train_scaled,x_test_scaled = scale_feature(x_train,x_test,'models/scaler.pkl')

    # Train and evaluate 
    grid_search = train_random_forest(x_train_scaled,y_train)
    model_evaluation(grid_search.best_estimator_,x_test_scaled,y_test,"Random Forest Classifier")

    # save model
    joblib.dump(grid_search.best_estimator_,"models/predict_flag_invoice.pkl")

if __name__ == "__main__":
    main()

