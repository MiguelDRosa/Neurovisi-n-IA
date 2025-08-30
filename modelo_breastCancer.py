
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential, load_model
import matplotlib.pyplot as plt
import numpy as np



img_height, img_width = 180, 180
batch_size = 32


train_dir = './datasets/breast_cancer/train'
test_dir = './datasets/breast_cancer/test'


train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    train_dir,
    image_size=(img_height, img_width),
    batch_size=batch_size,
    color_mode='rgb'
)

test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    test_dir,
    image_size=(img_height, img_width),
    batch_size=batch_size,
    color_mode='rgb'
)


class_names = train_ds.class_names
print("Clases:", class_names)  


normalization_layer = layers.Rescaling(1./255)
train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
test_ds = test_ds.map(lambda x, y: (normalization_layer(x), y))


model = Sequential([
    layers.Conv2D(32, 3, activation='relu', input_shape=(img_height, img_width, 3)),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(128, 3, activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(len(class_names), activation='softmax')
])


model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])


model.fit(train_ds, epochs=10)


model.evaluate(test_ds)


model.save('modelos_entrenados/modelo_cancer_mama.h5')
print("Modelo guardado como modelo_cancer_mama.h5")


def test_new_breast_image(img_path, model_path='modelo_cancer_mama.h5'):

    model = load_model(model_path)
    

    img = tf.keras.preprocessing.image.load_img(img_path, target_size=(img_height, img_width))
    img_array = tf.keras.preprocessing.image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, 0)  


    predictions = model.predict(img_array)
    predicted_label = np.argmax(predictions)


    plt.imshow(img_array[0])
    plt.title(f'Clasificación: {class_names[predicted_label]}')
    plt.axis('off')
    plt.show()

    return class_names[predicted_label]
