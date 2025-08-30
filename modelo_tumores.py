# Librerías necesarias
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential, load_model
import matplotlib.pyplot as plt
import numpy as np


# Parámetros    
img_height, img_width = 180, 180
batch_size = 32

# Ruta del dataset
train_dir = './datasets/Tumores/Training'
test_dir = './datasets/Tumores/Testing'

# Cargar dataset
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

# Nombres de clases
class_names = train_ds.class_names
print("Clases:", class_names)

# Normalizar los datos
normalization_layer = layers.Rescaling(1./255)
train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
test_ds = test_ds.map(lambda x, y: (normalization_layer(x), y))

# Crear el modelo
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

# Compilar el modelo
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Entrenar el modelo
model.fit(train_ds, epochs=10)

# Evaluar el modelo
model.evaluate(test_ds)

# Guardar el modelo en formato H5
model.save('modelos_entrenados/modelo_tumores.h5')
print("Modelo guardado como modelo_tumores.h5")

# Función para probar una imagen nueva
def test_new_brain_image(img_path, model_path='modelo_tumores.h5'):
    # Cargar modelo
    model = load_model(model_path)
    
    # Cargar imagen
    img = tf.keras.preprocessing.image.load_img(img_path, target_size=(img_height, img_width))
    img_array = tf.keras.preprocessing.image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, 0)  # (1, img_height, img_width, 3)

    # Predecir
    predictions = model.predict(img_array)
    predicted_label = np.argmax(predictions)

    # Mostrar imagen y predicción
    plt.imshow(img_array[0])
    plt.title(f'Clasificación: {class_names[predicted_label]}')
    plt.axis('off')
    plt.show()

    return class_names[predicted_label]

