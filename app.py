from flask import Flask, render_template, request
from flask_cors import cross_origin
import pickle

app = Flask(__name__) 

@app.route('/',methods=['GET'])  
@cross_origin()
def homePage():
    return render_template("index.html")

@app.route('/predict',methods=['POST','GET']) 
@cross_origin()
def index():
    if request.method == 'POST':
        try:
            gre_score=float(request.form['gre_score'])
            # toefl_score = float(request.form['toefl_score'])
            toefl_score = float(request.form['toefl_score']) if request.form.get('toefl_score') else 0
            university_rating = float(request.form['university_rating'])
            sop = float(request.form['sop'])
            lor = float(request.form['lor'])
            cgpa = float(request.form['cgpa'])
            is_research = request.form['research']
            if(is_research=='yes'):
                research=1
            else:
                research=0
            scaler=pickle.load(open("C:\\Users\\HP\\OneDrive\\Desktop\\University_Admission_Prediction\\scaling_model.pkl","rb"))
            predict_1 = scaler.transform([[gre_score,toefl_score,university_rating,sop,lor,cgpa,research]])

            filename = 'C:\\Users\\HP\\OneDrive\\Desktop\\University_Admission_Prediction\\ridge_regression_model.pkl'
            loaded_model = pickle.load(open(filename, 'rb'))
            prediction=loaded_model.predict(predict_1)
            print('prediction is', prediction)

            return render_template('results.html', prediction=prediction[0])
        except Exception as e:
            print('The Exception message is: ',e)
            return 'something is wrong'

    else:
        return render_template('index.html')

if __name__ == "__main__":
	app.run(debug=True)