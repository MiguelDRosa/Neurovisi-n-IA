import sys
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                            QLabel, QLineEdit, QTextEdit, QRadioButton, QPushButton, 
                            QGroupBox, QFileDialog, QMessageBox, QFormLayout, QComboBox,
                            QTabWidget, QDateEdit, QDoubleSpinBox, QProgressBar, QScrollArea)
from PyQt6.QtCore import Qt, QSize
from PyQt6.QtGui import QPixmap, QIcon, QFont, QPainter, QColor
from PyQt6.QtCharts import QChart, QChartView, QBarSet, QBarSeries, QBarCategoryAxis, QValueAxis
from fpdf import FPDF
from datetime import datetime
from PIL import Image, ImageOps
import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

class MedicalDiagnosisApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Sistema de Diagnóstico Médico Avanzado - IA")
        self.setGeometry(100, 100, 1400, 900)
        self.setWindowIcon(QIcon("medical_icon.png"))  # Asegúrate de tener este archivo
        self.setup_styles()
        
        # Variables
        self.current_image_path = ""
        self.selected_model = "neumonia"
        self.patient_data = {
            "name": "",
            "age": "",
            "birth_date": "",
            "gender": "Masculino",
            "id": "",
            "doctor": "",
            "specialty": "",
            "height": 0.0,
            "weight": 0.0,
            "blood_type": "A+",
            "allergies": "",
            "medications": "",
            "medical_history": "",
            "notes": ""
        }
        self.diagnosis_result = {
            "prediction": "Esperando diagnóstico...",
            "confidence": 0.0,
            "class_names": [],
            "probabilities": [],
            "diagnosis_notes": "",
            "recommendations": ""
        }
        
        # Configuración de modelos
        self.models = {
            "neumonia": {
                "path": 'modelos_entrenados/modelo_neumonia.h5',
                "class_names": ['NORMAL', 'PNEUMONIA'],
                "input_size": (180, 180),
                "diagnosis_notes": {
                    'NORMAL': "El análisis no muestra signos de neumonía. Los pulmones aparecen normales en la imagen.",
                    'PNEUMONIA': "Se detectaron signos de neumonía en la imagen. Se recomienda evaluación adicional."
                },
                "recommendations": {
                    'NORMAL': "Continuar con chequeos regulares. No se requiere tratamiento adicional.",
                    'PNEUMONIA': "Consulta con un especialista pulmonar. Pueden ser necesarias pruebas adicionales como análisis de sangre o cultivos."
                }
            },
            "breast_cancer": {
                "path": 'modelos_entrenados/modelo_cancer_mama.h5',
                "class_names": ['benigno', 'maligno'],
                "input_size": (180, 180),
                "diagnosis_notes": {
                    'benigno': "Los hallazgos sugieren una condición benigna. Sin embargo, se recomienda seguimiento.",
                    'maligno': "Se detectaron características sospechosas que podrían indicar malignidad."
                },
                "recommendations": {
                    'benigno': "Monitoreo periódico según indicación médica. Mantener controles anuales.",
                    'maligno': "Biopsia recomendada para confirmación. Consulta inmediata con oncólogo."
                }
            },
            "brain_tumor": {
                "path": 'modelos_entrenados/modelo_tumores.h5',
                "class_names": ['glioma_tumor', 'meningioma_tumor', 'no_tumor', 'pituitary_tumor'],
                "input_size": (180, 180),
                "diagnosis_notes": {
                    'glioma_tumor': "Presencia de características compatibles con glioma. Se requiere evaluación neuro-oncológica.",
                    'meningioma_tumor': "Hallazgos sugestivos de meningioma. Generalmente son benignos pero requieren seguimiento.",
                    'no_tumor': "No se observan masas tumorales en el estudio.",
                    'pituitary_tumor': "Se identificó posible adenoma pituitario. Evaluación endocrinológica recomendada."
                },
                "recommendations": {
                    'glioma_tumor': "Resonancia magnética con contraste y consulta con neurocirujano.",
                    'meningioma_tumor': "Monitoreo con imágenes periódicas. Cirugía si hay síntomas.",
                    'no_tumor': "Continuar con chequeos regulares según indicación médica.",
                    'pituitary_tumor': "Análisis hormonales y consulta con endocrinólogo."
                }
            }
        }
        
        # Cargar modelos
        self.loaded_models = {}
        self.load_models()
        
        # Configurar la interfaz
        self.init_ui()
    
    def setup_styles(self):
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f0f4f8;
                font-family: 'Segoe UI', Arial, sans-serif;
            }
            QGroupBox {
                background-color: white;
                border: 1px solid #d1d5db;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 15px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 3px;
                color: #2d3748;
                font-weight: bold;
            }
            QPushButton {
                background-color: #4f46e5;
                color: white;
                border: none;
                border-radius: 6px;
                padding: 8px 16px;
                font-weight: 500;
                min-width: 100px;
            }
            QPushButton:hover {
                background-color: #4338ca;
            }
            QPushButton:pressed {
                background-color: #3730a3;
            }
            QPushButton:disabled {
                background-color: #a5b4fc;
            }
            QLabel {
                color: #374151;
            }
            QLineEdit, QTextEdit, QComboBox, QDateEdit, QDoubleSpinBox {
                border: 1px solid #d1d5db;
                border-radius: 6px;
                padding: 6px;
                background-color: #ffffff;
            }
            QRadioButton {
                spacing: 8px;
            }
            QTabWidget::pane {
                border: 1px solid #d1d5db;
                border-radius: 6px;
                margin-top: 5px;
            }
            QTabBar::tab {
                padding: 8px 16px;
                background: #e2e8f0;
                border: 1px solid #d1d5db;
                border-bottom: none;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
                margin-right: 2px;
            }
            QTabBar::tab:selected {
                background: #ffffff;
                border-bottom: 2px solid #4f46e5;
                color: #4f46e5;
                font-weight: bold;
            }
            QProgressBar {
                border: 1px solid #d1d5db;
                border-radius: 4px;
                text-align: center;
            }
            QProgressBar::chunk {
                background-color: #4f46e5;
                width: 10px;
            }
        """)
    
    def load_models(self):
        try:
            # Configurar TensorFlow para evitar warnings y errores
            tf.get_logger().setLevel('ERROR')
            tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
            os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
            
            # Configuración para evitar problemas de memoria en GPU (si existe)
            gpus = tf.config.experimental.list_physical_devices('GPU')
            if gpus:
                try:
                    for gpu in gpus:
                        tf.config.experimental.set_memory_growth(gpu, True)
                except RuntimeError as e:
                    print(f"Error configurando GPU: {e}")
            
            for model_name, model_info in self.models.items():
                try:
                    # Verificar si el archivo del modelo existe
                    if not os.path.exists(model_info["path"]):
                        raise FileNotFoundError(f"Archivo del modelo no encontrado: {model_info['path']}")
                    
                    # Cargar modelo con opciones para compatibilidad
                    self.loaded_models[model_name] = tf.keras.models.load_model(
                        model_info["path"],
                        compile=False,
                        custom_objects=None
                    )
                    
                    # Forzar la construcción del modelo llamando a predict con un tensor de ceros
                    input_shape = model_info["input_size"] + (3,)  # Asumiendo imágenes RGB
                    dummy_input = np.zeros((1,) + input_shape, dtype=np.float32)
                    self.loaded_models[model_name].predict(dummy_input)
                    
                    self.statusBar().showMessage(f"Modelo {model_name} cargado correctamente", 5000)
                except Exception as e:
                    error_msg = f"Error al cargar el modelo {model_name}: {str(e)}"
                    print(error_msg)  # Para depuración
                    QMessageBox.warning(self, "Advertencia", error_msg)
                    self.loaded_models[model_name] = None
            
            if not any(self.loaded_models.values()):
                QMessageBox.critical(self, "Error", "No se pudo cargar ningún modelo. Verifica los archivos .h5")
                sys.exit(1)
                
        except Exception as e:
            error_msg = f"Error inicializando modelos: {str(e)}"
            print(error_msg)  # Para depuración
            QMessageBox.critical(self, "Error", error_msg)
            sys.exit(1)
    
    def init_ui(self):
        # Crear un widget central y un layout principal
        central_widget = QWidget()
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(20)
        
        # Configurar las columnas como lo hacías antes
        left_column = QVBoxLayout()
        left_column.setSpacing(15)
        self.setup_patient_info_section(left_column)
        
        right_column = QVBoxLayout()
        right_column.setSpacing(15)
        self.setup_diagnosis_section(right_column)
        
        main_layout.addLayout(left_column, 1)
        main_layout.addLayout(right_column, 2)
        
        # Crear un QScrollArea y configurarlo
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setWidget(central_widget)
        
        # Establecer el scroll_area como widget central
        self.setCentralWidget(scroll_area)
        
        # Barra de estado
        self.statusBar().showMessage("Listo")
    
    def setup_patient_info_section(self, layout):
        # Sección de información del paciente
        patient_group = QGroupBox("Información del Paciente")
        patient_layout = QFormLayout()
        patient_layout.setVerticalSpacing(10)
        patient_layout.setHorizontalSpacing(15)
        
        # Campos del formulario
        self.name_edit = QLineEdit()
        self.age_edit = QLineEdit()
        self.birth_date_edit = QDateEdit()
        self.birth_date_edit.setCalendarPopup(True)
        self.birth_date_edit.setDisplayFormat("dd/MM/yyyy")
        self.id_edit = QLineEdit()
        self.doctor_edit = QLineEdit()
        self.specialty_edit = QLineEdit()
        
        # Grupo de radio buttons para género
        gender_group = QWidget()
        gender_layout = QHBoxLayout(gender_group)
        gender_layout.setContentsMargins(0, 0, 0, 0)
        self.male_radio = QRadioButton("Masculino")
        self.female_radio = QRadioButton("Femenino")
        self.other_radio = QRadioButton("Otro")
        self.male_radio.setChecked(True)
        gender_layout.addWidget(self.male_radio)
        gender_layout.addWidget(self.female_radio)
        gender_layout.addWidget(self.other_radio)
        
        # Grupo de datos médicos
        self.height_spin = QDoubleSpinBox()
        self.height_spin.setRange(0.5, 2.5)
        self.height_spin.setSingleStep(0.01)
        self.height_spin.setSuffix(" m")
        
        self.weight_spin = QDoubleSpinBox()
        self.weight_spin.setRange(2, 200)
        self.weight_spin.setSingleStep(0.5)
        self.weight_spin.setSuffix(" kg")
        
        self.blood_type_combo = QComboBox()
        self.blood_type_combo.addItems(["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"])
        
        # Configurar campos de texto sin scroll vertical y expansión horizontal
        text_edit_style = """
            QTextEdit {
                border: 1px solid #d1d5db;
                border-radius: 6px;
                padding: 8px;
                background-color: #ffffff;
                min-height: 30px;
                max-height: 30px;
            }
            QScrollBar:vertical {
                width: 0px;
            }
        """
        
        self.allergies_edit = QTextEdit()
        self.allergies_edit.setStyleSheet(text_edit_style)
        self.allergies_edit.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        
        self.medications_edit = QTextEdit()
        self.medications_edit.setStyleSheet(text_edit_style)
        self.medications_edit.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        
        # Para campos más grandes como historial médico, permitir algo de altura
        self.medical_history_edit = QTextEdit()
        self.medical_history_edit.setStyleSheet("""
            QTextEdit {
                border: 1px solid #d1d5db;
                border-radius: 6px;
                padding: 8px;
                background-color: #ffffff;
                min-height: 60px;
            }
        """)
        
        self.notes_edit = QTextEdit()
        self.notes_edit.setStyleSheet("""
            QTextEdit {
                border: 1px solid #d1d5db;
                border-radius: 6px;
                padding: 8px;
                background-color: #ffffff;
                min-height: 80px;
            }
        """)

        # Agregar campos al formulario
        patient_layout.addRow("Nombre completo:", self.name_edit)
        patient_layout.addRow("Edad:", self.age_edit)
        patient_layout.addRow("Fecha de nacimiento:", self.birth_date_edit)
        patient_layout.addRow("Género:", gender_group)
        patient_layout.addRow("ID Paciente:", self.id_edit)
        patient_layout.addRow("Médico tratante:", self.doctor_edit)
        patient_layout.addRow("Especialidad:", self.specialty_edit)
        patient_layout.addRow("Estatura:", self.height_spin)
        patient_layout.addRow("Peso:", self.weight_spin)
        patient_layout.addRow("Tipo de sangre:", self.blood_type_combo)
        patient_layout.addRow("Alergias:", self.allergies_edit)
        patient_layout.addRow("Medicamentos:", self.medications_edit)
        patient_layout.addRow("Historial médico:", self.medical_history_edit)
        patient_layout.addRow("Notas adicionales:", self.notes_edit)
        
        # Botón para guardar información
        save_btn = QPushButton("Guardar Información")
        save_btn.clicked.connect(self.save_patient_info)
        save_btn.setIcon(QIcon.fromTheme("document-save"))
        
        patient_group.setLayout(patient_layout)
        layout.addWidget(patient_group)
        layout.addWidget(save_btn)
        
        # Sección de selección de modelo
        model_group = QGroupBox("Modelo de Diagnóstico")
        model_layout = QVBoxLayout()
        
        self.model_combo = QComboBox()
        self.model_combo.addItem("Neumonía (Rayos X)", "neumonia")
        self.model_combo.addItem("Cáncer de Mama", "breast_cancer")
        self.model_combo.addItem("Tumores Cerebrales", "brain_tumor")
        self.model_combo.currentIndexChanged.connect(self.model_changed)
        
        model_layout.addWidget(self.model_combo)
        model_group.setLayout(model_layout)
        layout.addWidget(model_group)
        
        # Botón para generar PDF
        pdf_btn = QPushButton("Generar Reporte PDF")
        pdf_btn.clicked.connect(self.generate_pdf)
        pdf_btn.setIcon(QIcon.fromTheme("document-export"))
        
        # Botón para limpiar todo
        clear_btn = QPushButton("Limpiar Todo")
        clear_btn.clicked.connect(self.clear_all)
        clear_btn.setIcon(QIcon.fromTheme("edit-clear"))
        
        # Layout para botones inferiores
        btn_layout = QHBoxLayout()
        btn_layout.addWidget(pdf_btn)
        btn_layout.addWidget(clear_btn)
        
        layout.addLayout(btn_layout)
        
        # Espaciador para empujar todo hacia arriba
        layout.addStretch()
    
    def setup_diagnosis_section(self, layout):
        # Sección de imagen
        image_group = QGroupBox("Diagnóstico por Imagen")
        image_layout = QVBoxLayout()
        
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(600, 400)
        self.image_label.setStyleSheet("""
            QLabel {
                background-color: #e5e7eb;
                border-radius: 8px;
            }
        """)
        
        # Botones de acción
        btn_layout = QHBoxLayout()
        load_btn = QPushButton("Cargar Imagen")
        load_btn.clicked.connect(self.load_image)
        load_btn.setIcon(QIcon.fromTheme("document-open"))
        
        self.diagnose_btn = QPushButton("Realizar Diagnóstico")
        self.diagnose_btn.clicked.connect(self.run_diagnosis)
        self.diagnose_btn.setIcon(QIcon.fromTheme("system-run"))
        self.diagnose_btn.setEnabled(False)
        
        btn_layout.addWidget(load_btn)
        btn_layout.addWidget(self.diagnose_btn)
        
        # Barra de progreso
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        
        image_layout.addWidget(self.image_label)
        image_layout.addLayout(btn_layout)
        image_layout.addWidget(self.progress_bar)
        
        # Widget de pestañas para resultados
        self.tab_widget = QTabWidget()
        
        # Pestaña 1: Resultados y gráfica
        self.results_tab = QWidget()
        self.setup_results_tab()
        self.tab_widget.addTab(self.results_tab, "Resultados")
        
        # Pestaña 2: Diagnóstico y recomendaciones
        self.diagnosis_tab = QWidget()
        self.setup_diagnosis_tab()
        self.tab_widget.addTab(self.diagnosis_tab, "Diagnóstico")
        
        image_layout.addWidget(self.tab_widget)
        image_group.setLayout(image_layout)
        layout.addWidget(image_group)
    
    def setup_results_tab(self):
        layout = QVBoxLayout(self.results_tab)
        
        # Resultado principal - Hacer más destacado
        self.result_label = QLabel(self.diagnosis_result["prediction"])
        self.result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.result_label.setStyleSheet("""
            QLabel {
                font-size: 24px;
                font-weight: bold;
                color: #4f46e5;
                padding: 15px;
                background-color: #f8fafc;
                border-radius: 10px;
                margin: 10px;
            }
        """)
        
        # Gráfico - Hacer más grande y con mejor presentación
        self.figure = plt.figure(figsize=(8, 4), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setMinimumSize(800, 400)  # Tamaño más grande
        
        # Layout para centrar la gráfica
        chart_layout = QHBoxLayout()
        chart_layout.addStretch()
        chart_layout.addWidget(self.canvas)
        chart_layout.addStretch()
        
        layout.addWidget(self.result_label)
        layout.addLayout(chart_layout)
        layout.addStretch()
    
    def setup_diagnosis_tab(self):
        layout = QVBoxLayout(self.diagnosis_tab)
        
        # Diagnóstico detallado
        self.diagnosis_label = QLabel("Diagnóstico:")
        self.diagnosis_text = QTextEdit()
        self.diagnosis_text.setReadOnly(True)
        self.diagnosis_text.setStyleSheet("background-color: #ffffff;")
        
        # Recomendaciones
        self.recommendations_label = QLabel("Recomendaciones:")
        self.recommendations_text = QTextEdit()
        self.recommendations_text.setReadOnly(True)
        self.recommendations_text.setStyleSheet("background-color: #ffffff;")
        
        layout.addWidget(self.diagnosis_label)
        layout.addWidget(self.diagnosis_text)
        layout.addWidget(self.recommendations_label)
        layout.addWidget(self.recommendations_text)
        layout.addStretch()
    
    def load_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar imagen", "", 
            "Imágenes (*.jpg *.jpeg *.png);;Todos los archivos (*)"
        )
        
        if file_path:
            self.current_image_path = file_path
            self.display_image(file_path)
            self.diagnose_btn.setEnabled(True)
            self.statusBar().showMessage(f"Imagen cargada: {os.path.basename(file_path)}", 5000)
            
            # Ejecutar diagnóstico automáticamente
            self.run_diagnosis()
    
    def display_image(self, path):
        try:
            image = Image.open(path)
            image = ImageOps.exif_transpose(image)  # Corregir orientación EXIF
            image.thumbnail((600, 400))
            image.save("temp.png", "PNG")  # Guardar temporalmente para mostrar en QLabel
            
            pixmap = QPixmap("temp.png")
            self.image_label.setPixmap(pixmap)
            os.remove("temp.png")  # Eliminar el archivo temporal
        except Exception as e:
            QMessageBox.critical(self, "Error", f"No se pudo cargar la imagen: {str(e)}")
    
    def run_diagnosis(self):
        if not self.current_image_path:
            QMessageBox.warning(self, "Advertencia", "Por favor seleccione una imagen primero.")
            return
        
        model_key = self.model_combo.currentData()
        model = self.loaded_models.get(model_key)
        model_info = self.models.get(model_key)
        
        if model is None:
            QMessageBox.critical(self, "Error", "Modelo no cargado correctamente.")
            return
        
        try:
            self.progress_bar.setVisible(True)
            self.progress_bar.setValue(10)
            self.statusBar().showMessage("Procesando diagnóstico...")
            QApplication.processEvents()  # Actualizar la UI
            
            # Cargar y preprocesar la imagen
            img = Image.open(self.current_image_path)
            img = ImageOps.exif_transpose(img)  # Corregir orientación EXIF
            img = img.convert('RGB')  # Asegurar que sea RGB
            img = img.resize(model_info["input_size"])
            
            self.progress_bar.setValue(30)
            QApplication.processEvents()
            
            img_array = tf.keras.preprocessing.image.img_to_array(img)
            img_array = tf.expand_dims(img_array, 0) / 255.0  # Normalizar
            
            self.progress_bar.setValue(50)
            QApplication.processEvents()
            
            # Realizar predicción
            predictions = model.predict(img_array)
            predicted_class = np.argmax(predictions[0])
            confidence = np.max(predictions[0]) * 100
            
            self.progress_bar.setValue(80)
            QApplication.processEvents()
            
            # Obtener nombre de la clase
            class_name = model_info["class_names"][predicted_class]
            
            # Actualizar resultados
            self.diagnosis_result = {
                "prediction": f"Resultado: {class_name} (Confianza: {confidence:.2f}%)",
                "confidence": confidence,
                "class_names": model_info["class_names"],
                "probabilities": predictions[0].tolist(),
                "diagnosis_notes": model_info["diagnosis_notes"].get(class_name, "No hay notas de diagnóstico disponibles."),
                "recommendations": model_info["recommendations"].get(class_name, "No hay recomendaciones específicas.")
            }
            
            # Actualizar UI
            self.update_results_ui()
            self.progress_bar.setValue(100)
            self.statusBar().showMessage("Diagnóstico completado", 5000)
            
            # Ocultar barra de progreso después de 2 segundos
            tf.keras.backend.clear_session()  # Limpiar memoria de TensorFlow
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error durante el diagnóstico: {str(e)}")
            self.result_label.setText("Error en el diagnóstico")
            self.statusBar().showMessage("Error en el diagnóstico")
        finally:
            self.progress_bar.setVisible(False)
    
    def update_results_ui(self):
        # Actualizar resultado principal
        self.result_label.setText(self.diagnosis_result["prediction"])
        
        # Actualizar gráfico de confianza con mejor presentación
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        
        # Configurar colores y estilo - REMOVER LA LÍNEA QUE USA SEABORN
        colors = ['#4f46e5' if prob == max(self.diagnosis_result["probabilities"]) 
                else '#a5b4fc' for prob in self.diagnosis_result["probabilities"]]
        
        # Crear gráfico de barras
        bars = ax.bar(
            self.diagnosis_result["class_names"],
            [p * 100 for p in self.diagnosis_result["probabilities"]],
            color=colors,
            width=0.6
        )
        
        # Mejorar presentación
        ax.set_title('Probabilidad por clase', fontsize=14, pad=20)
        ax.set_ylabel('Probabilidad (%)', fontsize=12)
        ax.set_ylim(0, 110)
        ax.tick_params(axis='both', which='major', labelsize=10)
        ax.grid(True, linestyle='--', alpha=0.6)
        
        # Añadir valores en las barras
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}%',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        # Ajustar diseño
        self.figure.tight_layout()
        self.canvas.draw()
        
        # Actualizar pestaña de diagnóstico
        self.diagnosis_text.setText(self.diagnosis_result["diagnosis_notes"])
        self.recommendations_text.setText(self.diagnosis_result["recommendations"])

    def save_patient_info(self):
        # Validar campos obligatorios
        if not self.name_edit.text() or not self.id_edit.text():
            QMessageBox.warning(self, "Advertencia", "Nombre e ID del paciente son campos obligatorios.")
            return
        
        # Guardar información
        self.patient_data = {
            "name": self.name_edit.text(),
            "age": self.age_edit.text(),
            "birth_date": self.birth_date_edit.date().toString("dd/MM/yyyy"),
            "gender": "Masculino" if self.male_radio.isChecked() else "Femenino" if self.female_radio.isChecked() else "Otro",
            "id": self.id_edit.text(),
            "doctor": self.doctor_edit.text(),
            "specialty": self.specialty_edit.text(),
            "height": self.height_spin.value(),
            "weight": self.weight_spin.value(),
            "blood_type": self.blood_type_combo.currentText(),
            "allergies": self.allergies_edit.toPlainText(),
            "medications": self.medications_edit.toPlainText(),
            "medical_history": self.medical_history_edit.toPlainText(),
            "notes": self.notes_edit.toPlainText()
        }
        
        QMessageBox.information(self, "Información", "Datos del paciente guardados correctamente.")
        self.statusBar().showMessage("Información del paciente guardada", 5000)
    
    def generate_pdf(self):
        # Validar que haya información para generar el reporte
        if not self.patient_data["name"] or not self.diagnosis_result["prediction"] or not self.current_image_path:
            QMessageBox.warning(self, "Advertencia", "Falta información para generar el reporte.")
            return
        
        try:
            # Crear PDF
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Arial", size=12)
            
            # Encabezado con logo y título
            pdf.set_font("Arial", 'B', 16)
            pdf.cell(0, 10, "Reporte de Diagnóstico Médico", 0, 1, 'C')
            pdf.ln(10)
            
            # Información del paciente
            pdf.set_font("Arial", 'B', 14)
            pdf.cell(0, 10, "Información del Paciente", 0, 1)
            pdf.set_font("Arial", size=12)
            
            pdf.cell(40, 10, "Nombre:", 0, 0)
            pdf.cell(0, 10, self.patient_data["name"], 0, 1)
            
            pdf.cell(40, 10, "Edad:", 0, 0)
            pdf.cell(0, 10, self.patient_data["age"], 0, 1)
            
            pdf.cell(40, 10, "Fecha Nac.:", 0, 0)
            pdf.cell(0, 10, self.patient_data["birth_date"], 0, 1)
            
            pdf.cell(40, 10, "Género:", 0, 0)
            pdf.cell(0, 10, self.patient_data["gender"], 0, 1)
            
            pdf.cell(40, 10, "ID Paciente:", 0, 0)
            pdf.cell(0, 10, self.patient_data["id"], 0, 1)
            
            pdf.cell(40, 10, "Médico:", 0, 0)
            pdf.cell(0, 10, self.patient_data["doctor"], 0, 1)
            
            pdf.cell(40, 10, "Especialidad:", 0, 0)
            pdf.cell(0, 10, self.patient_data["specialty"], 0, 1)
            
            pdf.cell(40, 10, "Estatura:", 0, 0)
            pdf.cell(0, 10, f"{self.patient_data['height']} m", 0, 1)
            
            pdf.cell(40, 10, "Peso:", 0, 0)
            pdf.cell(0, 10, f"{self.patient_data['weight']} kg", 0, 1)
            
            pdf.cell(40, 10, "Tipo sangre:", 0, 0)
            pdf.cell(0, 10, self.patient_data["blood_type"], 0, 1)
            
            pdf.ln(5)
            
            # Información médica adicional
            if self.patient_data["allergies"]:
                pdf.multi_cell(0, 10, f"Alergias: {self.patient_data['allergies']}")
            
            if self.patient_data["medications"]:
                pdf.multi_cell(0, 10, f"Medicamentos: {self.patient_data['medications']}")
            
            if self.patient_data["medical_history"]:
                pdf.multi_cell(0, 10, f"Historial médico: {self.patient_data['medical_history']}")
            
            pdf.ln(10)
            
            # Información del diagnóstico
            pdf.set_font("Arial", 'B', 14)
            pdf.cell(0, 10, "Resultados del Diagnóstico", 0, 1)
            pdf.set_font("Arial", size=12)
            
            pdf.cell(40, 10, "Modelo usado:", 0, 0)
            pdf.cell(0, 10, self.model_combo.currentText(), 0, 1)
            
            pdf.cell(40, 10, "Resultado:", 0, 0)
            pdf.cell(0, 10, self.diagnosis_result["prediction"], 0, 1)
            
            # Agregar gráfico al PDF
            pdf.ln(10)
            pdf.set_font("Arial", 'B', 12)
            pdf.cell(0, 10, "Probabilidades por clase:", 0, 1)
            
            # Guardar gráfico temporalmente
            chart_path = "temp_chart.png"
            self.figure.savefig(chart_path, dpi=100, bbox_inches='tight')
            pdf.image(chart_path, x=10, w=180)
            os.remove(chart_path)
            
            # Diagnóstico detallado
            pdf.ln(10)
            pdf.set_font("Arial", 'B', 12)
            pdf.cell(0, 10, "Diagnóstico detallado:", 0, 1)
            pdf.set_font("Arial", size=12)
            pdf.multi_cell(0, 10, self.diagnosis_result["diagnosis_notes"])
            
            # Recomendaciones
            pdf.ln(5)
            pdf.set_font("Arial", 'B', 12)
            pdf.cell(0, 10, "Recomendaciones:", 0, 1)
            pdf.set_font("Arial", size=12)
            pdf.multi_cell(0, 10, self.diagnosis_result["recommendations"])
            
            # Agregar imagen al PDF
            pdf.ln(10)
            pdf.set_font("Arial", 'B', 12)
            pdf.cell(0, 10, "Imagen Analizada", 0, 1)
            
            try:
                # Redimensionar imagen para el PDF
                img = Image.open(self.current_image_path)
                img = ImageOps.exif_transpose(img)
                img.thumbnail((100, 100))
                img_path = "temp_img.png"
                img.save(img_path, "PNG")
                
                pdf.image(img_path, x=10, w=180)
                os.remove(img_path)
            except Exception as e:
                pdf.multi_cell(0, 10, f"No se pudo incluir la imagen en el reporte: {str(e)}")
            
            # Pie de página
            pdf.ln(10)
            pdf.set_font("Arial", 'I', 10)
            pdf.cell(0, 10, f"Reporte generado el {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}", 0, 1, 'C')
            
            # Guardar el PDF
            file_path, _ = QFileDialog.getSaveFileName(
                self, "Guardar Reporte PDF", 
                f"Reporte_{self.patient_data['name'].replace(' ', '_')}_{datetime.now().strftime('%Y%m%d')}.pdf", 
                "PDF Files (*.pdf)"
            )
            
            if file_path:
                pdf.output(file_path)
                QMessageBox.information(self, "Éxito", f"Reporte PDF generado correctamente:\n{file_path}")
                self.statusBar().showMessage(f"Reporte PDF guardado: {file_path}", 10000)
        
        except Exception as e:
            QMessageBox.critical(self, "Error", f"No se pudo generar el PDF: {str(e)}")
    
    def clear_all(self):
        # Limpiar campos del paciente
        self.name_edit.clear()
        self.age_edit.clear()
        self.birth_date_edit.setDate(datetime.now().date())
        self.male_radio.setChecked(True)
        self.id_edit.clear()
        self.doctor_edit.clear()
        self.specialty_edit.clear()
        self.height_spin.setValue(1.70)
        self.weight_spin.setValue(70.0)
        self.blood_type_combo.setCurrentIndex(0)
        self.allergies_edit.clear()
        self.medications_edit.clear()
        self.medical_history_edit.clear()
        self.notes_edit.clear()
        
        # Limpiar diagnóstico
        self.current_image_path = ""
        self.image_label.clear()
        self.image_label.setText("Seleccione una imagen para diagnóstico")
        self.diagnose_btn.setEnabled(False)
        
        # Restablecer resultados
        self.diagnosis_result = {
            "prediction": "Esperando diagnóstico...",
            "confidence": 0.0,
            "class_names": [],
            "probabilities": [],
            "diagnosis_notes": "",
            "recommendations": ""
        }
        
        # Actualizar UI
        self.result_label.setText(self.diagnosis_result["prediction"])
        self.diagnosis_text.clear()
        self.recommendations_text.clear()
        
        # Limpiar gráfico
        self.figure.clear()
        self.canvas.draw()
        
        self.statusBar().showMessage("Todos los campos han sido limpiados", 5000)
    
    def model_changed(self):
        self.selected_model = self.model_combo.currentData()
        self.statusBar().showMessage(f"Modelo seleccionado: {self.model_combo.currentText()}", 3000)
        
        # Si ya hay una imagen cargada, ejecutar diagnóstico automáticamente
        if self.current_image_path:
            self.run_diagnosis()
    
    def closeEvent(self, event):
        # Limpiar recursos antes de cerrar
        reply = QMessageBox.question(
            self, 'Confirmar Salida',
            '¿Está seguro que desea salir de la aplicación?',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No
        )
        
        if reply == QMessageBox.StandardButton.Yes:
            # Limpiar modelos de TensorFlow
            for model in self.loaded_models.values():
                if model is not None:
                    tf.keras.backend.clear_session()
            
            # Eliminar archivos temporales si existen
            for temp_file in ["temp.png", "temp_chart.png", "temp_img.png"]:
                if os.path.exists(temp_file):
                    try:
                        os.remove(temp_file)
                    except:
                        pass
            
            event.accept()
        else:
            event.ignore()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # Configurar estilo y fuente por defecto
    font = QFont()
    font.setFamily("Segoe UI")
    font.setPointSize(10)
    app.setFont(font)
    
    window = MedicalDiagnosisApp()
    window.show()
    sys.exit(app.exec())