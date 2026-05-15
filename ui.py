# ui.py
from PySide6 import QtWidgets, QtCore, QtGui
from PySide6.QtCharts import QChart, QChartView, QLineSeries, QValueAxis, QDateTimeAxis

class Ui_MWindow:
    def setupUI(self):
        self.resize(1550, 840)
        # 【修改 4】去掉了窗口标题的括号内容
        self.setWindowTitle('人体识别与追踪系统')
        self.setWindowIcon(QtGui.QIcon('logo.ico'))

        centralWidget = QtWidgets.QWidget(self)
        self.setCentralWidget(centralWidget)
        
        mainLayout = QtWidgets.QVBoxLayout(centralWidget)
        mainLayout.setContentsMargins(10, 10, 10, 10)

        # ==========================================
        # === 顶部: 采用 Grid 布局，确保主标题绝对居中
        # ==========================================
        headerFrame = QtWidgets.QFrame()
        headerFrame.setObjectName("headerFrame")
        headerLayout = QtWidgets.QGridLayout(headerFrame)
        headerLayout.setContentsMargins(15, 8, 15, 8) 

        self.clockLabel = QtWidgets.QLabel("加载时间中...")
        self.clockLabel.setStyleSheet("font-size: 15px; font-weight: bold; color: #34495e;")
        self.clockLabel.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        
        self.mainTitleLabel = QtWidgets.QLabel("基于YOLO和DeepSORT的人体识别和追踪")
        self.mainTitleLabel.setStyleSheet("font-size: 24px; font-weight: bold; color: #2980b9;")
        self.mainTitleLabel.setAlignment(QtCore.Qt.AlignCenter)
        
        self.infoLabel = QtWidgets.QLabel("物理与光电工程学院 | 光电信息科学与工程 | 光电12201班 | 汪子劲")
        # 【修改 1】让右边的字体大小、粗细和颜色与左侧时钟完全保持一致
        self.infoLabel.setStyleSheet("font-size: 15px; font-weight: bold; color: #34495e;")
        self.infoLabel.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)

        headerLayout.addWidget(self.clockLabel, 0, 0)
        headerLayout.addWidget(self.mainTitleLabel, 0, 1)
        headerLayout.addWidget(self.infoLabel, 0, 2)
        headerLayout.setColumnStretch(0, 1)
        headerLayout.setColumnStretch(1, 0)
        headerLayout.setColumnStretch(2, 1)
        
        mainLayout.addWidget(headerFrame)

        # === 下方: 三大并排专栏布局 ===
        colsLayout = QtWidgets.QHBoxLayout()
        mainLayout.addLayout(colsLayout)

        # ==========================================
        # === 左边布局 (Left Column): 控制面板 + 系统日志
        # ==========================================
        leftLayout = QtWidgets.QVBoxLayout()
        leftLayout.setContentsMargins(0, 0, 0, 0)
        leftLayout.setSpacing(10)

        controlGroup = QtWidgets.QGroupBox("控制面板")
        controlGroup.setObjectName("controlGroup")
        controlLayout = QtWidgets.QVBoxLayout(controlGroup)
        controlLayout.setSpacing(8) 
        
        selectionGrid = QtWidgets.QGridLayout()
        selectionGrid.setVerticalSpacing(8)
        
        camLabel = QtWidgets.QLabel("摄像头选择:")
        selectionGrid.addWidget(camLabel, 0, 0)
        self.cameraCombo = QtWidgets.QComboBox()
        self.cameraCombo.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        selectionGrid.addWidget(self.cameraCombo, 0, 1) 
        self.refreshCamBtn = QtWidgets.QPushButton("🔄")
        self.refreshCamBtn.setObjectName("smallIconBtn") # 【修改 2】绑定 QSS 中专属的小图标样式
        self.refreshCamBtn.setFixedSize(40, 28)
        selectionGrid.addWidget(self.refreshCamBtn, 0, 2) 
        
        modelLabel = QtWidgets.QLabel("模型选择:")
        selectionGrid.addWidget(modelLabel, 1, 0)
        self.modelCombo = QtWidgets.QComboBox()
        self.modelCombo.addItems(['yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt', 'yolov8n-pose.pt', 'yolov8s-pose.pt'])
        self.modelCombo.setCurrentText('yolov8s.pt') 
        self.modelCombo.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        selectionGrid.addWidget(self.modelCombo, 1, 1) 
        self.openModelDirBtn = QtWidgets.QPushButton("📂")
        self.openModelDirBtn.setObjectName("smallIconBtn") # 【修改 2】绑定 QSS 中专属的小图标样式
        self.openModelDirBtn.setFixedSize(40, 28)
        selectionGrid.addWidget(self.openModelDirBtn, 1, 2) 
        
        controlLayout.addLayout(selectionGrid)
        
        # 【修改 3】移除了所有 label.setFixedWidth()，解除宽度封印，文字自然显示防止截断
        confLayout = QtWidgets.QHBoxLayout()
        self.confLabel = QtWidgets.QLabel("置信度 (Conf): 0.50")
        self.confSlider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.confSlider.setRange(1, 100) 
        self.confSlider.setValue(50) 
        confLayout.addWidget(self.confLabel)
        confLayout.addWidget(self.confSlider)
        controlLayout.addLayout(confLayout)

        self.deepSortCheck = QtWidgets.QCheckBox("启用 DeepSORT 身份追踪")
        self.deepSortCheck.setChecked(True)
        self.deepSortCheck.setStyleSheet("font-weight: bold; color: #34495e;")
        controlLayout.addWidget(self.deepSortCheck)

        distLayout = QtWidgets.QHBoxLayout()
        self.distLabel = QtWidgets.QLabel("特征匹配 (MAX_DIST): 0.20")
        self.distSlider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.distSlider.setRange(1, 100) 
        self.distSlider.setValue(20) 
        distLayout.addWidget(self.distLabel)
        distLayout.addWidget(self.distSlider)
        controlLayout.addLayout(distLayout)

        ageLayout = QtWidgets.QHBoxLayout()
        self.ageLabel = QtWidgets.QLabel("生命周期 (MAX_AGE): 70")
        self.ageSlider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.ageSlider.setRange(1, 200) 
        self.ageSlider.setValue(70) 
        ageLayout.addWidget(self.ageLabel)
        ageLayout.addWidget(self.ageSlider)
        controlLayout.addLayout(ageLayout)
        
        line = QtWidgets.QFrame()
        line.setFrameShape(QtWidgets.QFrame.HLine)
        line.setFrameShadow(QtWidgets.QFrame.Sunken)
        controlLayout.addWidget(line)

        self.camBtn   = QtWidgets.QPushButton('打开摄像头')
        self.inferBtn = QtWidgets.QPushButton('开启推理')
        self.recordBtn = QtWidgets.QPushButton('开始录像')
        self.stopBtn  = QtWidgets.QPushButton('彻底停止')
        self.inferVideoBtn = QtWidgets.QPushButton('视频文件离线推理')
        
        self.camBtn.setObjectName("camBtn")
        self.inferBtn.setObjectName("inferBtn")
        self.recordBtn.setObjectName("recordBtn")
        self.stopBtn.setObjectName("stopBtn")
        self.inferVideoBtn.setObjectName("inferVideoBtn")
        
        controlLayout.addWidget(self.camBtn)
        controlLayout.addWidget(self.inferBtn)
        controlLayout.addWidget(self.recordBtn)
        controlLayout.addWidget(self.stopBtn)
        controlLayout.addWidget(self.inferVideoBtn)

        folderLayout = QtWidgets.QHBoxLayout()
        self.openDataDirBtn = QtWidgets.QPushButton('📂 数据')
        self.openVideoDirBtn = QtWidgets.QPushButton('📂 录像')
        self.openImageDirBtn = QtWidgets.QPushButton('📂 截图')
        self.openInferDirBtn = QtWidgets.QPushButton('📂 推理')
        
        folderLayout.addWidget(self.openDataDirBtn)
        folderLayout.addWidget(self.openVideoDirBtn)
        folderLayout.addWidget(self.openImageDirBtn)
        folderLayout.addWidget(self.openInferDirBtn)
        controlLayout.addLayout(folderLayout)
        
        leftLayout.addWidget(controlGroup)

        logGroup = QtWidgets.QGroupBox("系统日志")
        logGroup.setObjectName("logGroup")
        logLayout = QtWidgets.QVBoxLayout(logGroup)
        
        self.textLog = QtWidgets.QTextBrowser()
        self.textLog.setObjectName("logBrowser")
        
        logBtnLayout = QtWidgets.QHBoxLayout()
        self.logTimeCheck = QtWidgets.QCheckBox("时间戳")
        self.logTimeCheck.setChecked(True) 
        self.clearLogBtn = QtWidgets.QPushButton('清空')
        self.saveLogBtn = QtWidgets.QPushButton('保存')
        self.openLogDirBtn = QtWidgets.QPushButton('📂 日志') 
        
        logBtnLayout.addWidget(self.logTimeCheck)
        logBtnLayout.addWidget(self.clearLogBtn)
        logBtnLayout.addWidget(self.saveLogBtn)
        logBtnLayout.addWidget(self.openLogDirBtn)
        
        logLayout.addWidget(self.textLog)
        logLayout.addLayout(logBtnLayout)
        
        leftLayout.addWidget(logGroup)
        colsLayout.addLayout(leftLayout, stretch=2)

        # ==========================================
        # === 中间布局 (Middle Column): 处理后 + 原始画面
        # ==========================================
        middleLayout = QtWidgets.QVBoxLayout()
        middleLayout.setContentsMargins(0, 0, 0, 0)
        middleLayout.setSpacing(15)

        treatedWrapper = QtWidgets.QWidget()
        treatedWrapper.setFixedWidth(646) 
        topVideoLayout = QtWidgets.QVBoxLayout(treatedWrapper)
        topVideoLayout.setContentsMargins(0, 0, 0, 0)
        topVideoLayout.setSpacing(5)
        
        treatedHeaderLayout = QtWidgets.QHBoxLayout()
        treatedTitle = QtWidgets.QLabel("AI 推理结果")
        treatedTitle.setFixedHeight(25)
        treatedTitle.setStyleSheet("font-size: 15px; font-weight: bold; color: #34495e;")
        self.treatedShotBtn = QtWidgets.QPushButton("截图")
        
        treatedHeaderLayout.addWidget(treatedTitle)
        treatedHeaderLayout.addStretch()
        treatedHeaderLayout.addWidget(self.treatedShotBtn)
        
        self.label_treated = QtWidgets.QLabel()
        self.label_treated.setFixedSize(640, 360)
        self.label_treated.setAlignment(QtCore.Qt.AlignCenter)
        self.label_treated.setObjectName("videoScreen")
        
        topVideoLayout.addLayout(treatedHeaderLayout)
        topVideoLayout.addWidget(self.label_treated)
        
        middleLayout.addWidget(treatedWrapper, 0, QtCore.Qt.AlignHCenter)

        oriWrapper = QtWidgets.QWidget()
        oriWrapper.setFixedWidth(646)
        bottomVideoLayout = QtWidgets.QVBoxLayout(oriWrapper)
        bottomVideoLayout.setContentsMargins(0, 0, 0, 0)
        bottomVideoLayout.setSpacing(5)
        
        oriHeaderLayout = QtWidgets.QHBoxLayout()
        oriTitle = QtWidgets.QLabel("视频源")
        oriTitle.setFixedHeight(25) 
        oriTitle.setStyleSheet("font-size: 15px; font-weight: bold; color: #34495e;")
        self.oriShotBtn = QtWidgets.QPushButton("截图")
        
        oriHeaderLayout.addWidget(oriTitle)
        oriHeaderLayout.addStretch()
        oriHeaderLayout.addWidget(self.oriShotBtn)
        
        self.label_ori_video = QtWidgets.QLabel()
        self.label_ori_video.setFixedSize(640, 360)
        self.label_ori_video.setAlignment(QtCore.Qt.AlignCenter)
        self.label_ori_video.setObjectName("videoScreen")
        
        bottomVideoLayout.addLayout(oriHeaderLayout)
        bottomVideoLayout.addWidget(self.label_ori_video)
        
        middleLayout.addWidget(oriWrapper, 0, QtCore.Qt.AlignHCenter)
        
        colsLayout.addLayout(middleLayout, stretch=3) 

        # ==========================================
        # === 右边布局 (Right Column): 人数图表 + 识别结果
        # ==========================================
        rightLayout = QtWidgets.QVBoxLayout()
        rightLayout.setContentsMargins(0, 0, 0, 0)
        rightLayout.setSpacing(10)

        chartWidget = QtWidgets.QWidget()
        chartWidget.setFixedHeight(290)
        chartLayout = QtWidgets.QVBoxLayout(chartWidget)
        chartLayout.setContentsMargins(0, 0, 0, 0)
        self.chartTitleLabel = QtWidgets.QLabel("实时画面检测人数: 0 人")
        self.chartTitleLabel.setStyleSheet("font-size: 15px; font-weight: bold; color: #34495e;")
        
        self.series = QLineSeries()
        self.chart = QChart()
        self.chart.addSeries(self.series)
        self.chart.legend().hide()
        self.chart.setMargins(QtCore.QMargins(10, 10, 10, 10))
        
        font = QtGui.QFont("Microsoft YaHei", 9)
        self.axisX = QDateTimeAxis()
        self.axisX.setLabelsFont(font)
        self.axisX.setFormat("HH:mm:ss") 
        self.axisX.setTickCount(5) 
        
        self.axisY = QValueAxis()
        self.axisY.setLabelsFont(font)
        self.axisY.setRange(0, 5)
        self.axisY.setLabelFormat("%d")
        self.axisY.setTickCount(6)
        
        self.chart.addAxis(self.axisX, QtCore.Qt.AlignBottom)
        self.chart.addAxis(self.axisY, QtCore.Qt.AlignLeft)   
        self.series.attachAxis(self.axisX)                    
        self.series.attachAxis(self.axisY)     
        
        self.chartView = QChartView(self.chart)
        self.chartView.setRenderHint(QtGui.QPainter.Antialiasing)
        chartLayout.addWidget(self.chartTitleLabel)
        chartLayout.addWidget(self.chartView)
        rightLayout.addWidget(chartWidget) 

        trackContainer = QtWidgets.QWidget()
        trackVLayout = QtWidgets.QVBoxLayout(trackContainer)
        trackVLayout.setContentsMargins(0, 5, 0, 0) 
        
        trackTitle = QtWidgets.QLabel("身份识别结果")
        trackTitle.setStyleSheet("font-size: 15px; font-weight: bold; color: #34495e;")
        trackVLayout.addWidget(trackTitle)
        
        self.trackInfoBox = QtWidgets.QTextBrowser()
        self.trackInfoBox.setObjectName("trackInfoBox")
        trackVLayout.addWidget(self.trackInfoBox)
        
        rightLayout.addWidget(trackContainer)
        colsLayout.addLayout(rightLayout, stretch=2)