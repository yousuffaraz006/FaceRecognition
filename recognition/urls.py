from django.urls import path
from . import views

app_name = 'recognition'

urlpatterns = [
    path('', views.home, name='home'),
    path('upload/', views.upload_image, name='upload_image'),
    path('save-person/', views.save_new_person, name='save_new_person'),
]