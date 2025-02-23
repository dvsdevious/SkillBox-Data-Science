from datetime import datetime
import pandas as pd
import dill

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import FunctionTransformer
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.svm import SVC

def filter_data(df):
    columns_to_drop = [
        'id',
        'url',
        'region',
        'region_url',
        'price',
        'manufacturer',
        'image_url',
        'description',
        'posting_date',
        'lat',
        'long'
    ]
    return df.drop(columns_to_drop, axis=1)


def calc_outliers(df):
    def calc_boundaries(x):
        q25 = x.quantile(0.25)
        q75 = x.quantile(0.75)
        iqr = q75 - q25
        boundaries = (q25 - 1.5 * iqr, q75 + 1.5 * iqr)

        return boundaries

    df_year = df.copy()

    boundaries = calc_boundaries(df_year['year'])

    df_year.loc[df['year'] < boundaries[0], 'year'] = round(boundaries[0])
    df_year.loc[df['year'] > boundaries[1], 'year'] = round(boundaries[1])

    return df_year

def new_categories(df):
    df_short = df.copy()

    def short_model(x):
        import pandas
        if not pandas.isna(x):
            return x.lower().split(' ')[0]
        else:
            return x

    df_short.loc[:, 'short_model'] = df_short['model'].apply(short_model)
    df_short.loc[:, 'age_category'] = df_short['year'].apply(lambda x: 'new' if x > 2013 else ('old' if x < 2006 else 'average'))
    return df_short


def main():
    df = pd.read_csv('data/homework.csv')

    X = df.drop(['price_category'], axis=1)
    y = df['price_category']

    numerical_features = make_column_selector(dtype_include=['int64', 'float64'])
    categorical_features = make_column_selector(dtype_include=object)

    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])
    column_transformer = ColumnTransformer(transformers=[
        ('numerical', numerical_transformer, numerical_features),
        ('categorical', categorical_transformer, categorical_features),
    ])

    preprocessor = Pipeline(steps=[
        ('filter', FunctionTransformer(filter_data)),
        ('outliers', FunctionTransformer(calc_outliers)),
        ('new_features', FunctionTransformer(new_categories)),
        ('column_transformer', column_transformer)
    ])

    models = (
        LogisticRegression(solver='liblinear'),
        RandomForestClassifier(),
        SVC()
    )

    best_score = .0
    best_pipe = None
    for model in models:
        pipe = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', model)
        ])
        score = cross_val_score(pipe, X, y, cv=4, scoring='accuracy')
        print(f'model: {type(model).__name__}, acc_mean: {score.mean():.4f}, acc_std: {score.std():.4f}')

        if score.mean() > best_score:
            best_score = score.mean()
            best_pipe = pipe

    print(f'best model: {type(best_pipe.named_steps["classifier"]).__name__}, accuracy: {score.mean():.4f}')

    best_pipe.fit(X,y)
    with open ('cars_pipe.pkl', 'wb') as file:
        dill.dump( {
            'model':best_pipe,
            'metadata':{
                'name':'Car price prediction model',
                'author':'Daria S.',
                'version':1,
                'date':datetime.now(),
                'type':type(best_pipe.named_steps["classifier"]).__name__,
                'accuracy':best_score
            }
        }, file, recurse=True)


if __name__ == '__main__':
    main()

# See PyCharm help at https://www.jetbrains.com/help/pycharm/
