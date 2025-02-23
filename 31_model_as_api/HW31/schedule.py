import dill
from apscheduler.schedulers.blocking import BlockingScheduler
from datetime import datetime
import pandas as pd
import tzlocal


sched = BlockingScheduler(timezone=tzlocal.get_localzone_name())
df = pd.read_csv('model/data/homework.csv')
with open('model/cars_pipe.pkl', 'rb') as file:
   model = dill.load(file)

@sched.scheduled_job('cron', second='*/5')
def on_time():
    data = df.sample(frac=0.05)
    data['predicted_price_category']=model['model'].predict(data)
    print(data[['id', 'price',"predicted_price_category"]])

if __name__ == '__main__':
    sched.start()