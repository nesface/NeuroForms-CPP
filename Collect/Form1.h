#pragma once
#include "Process.h"
#include <iostream>
#include <fstream>
#include <string>
#include <cmath>
#include "MNIST.h"




namespace CppCLRWinformsProjekt {
	using std::fabs;
    using namespace System;
	using namespace System::ComponentModel;
	using namespace System::Collections;
	using namespace System::Windows::Forms;
	using namespace System::Data;
	using namespace System::Drawing;
	using namespace System::IO;
	using namespace System::Globalization;



	/// <summary>
	/// Zusammenfassung für Form1
	/// </summary>
	public ref class Form1 : public System::Windows::Forms::Form
	{
	public:
		Form1(void)
		{
			InitializeComponent();
			//
			//TODO: Konstruktorcode hier hinzufügen.
			//
			 // Der Inhalt der Methode darf nicht mit dem Code-Editor geändert werden.
			if (System::ComponentModel::LicenseManager::UsageMode ==
				System::ComponentModel::LicenseUsageMode::Designtime)
			{
				return;
			}
		}

	protected:
		/// <summary>
		/// Verwendete Ressourcen bereinigen.
		/// </summary>
		~Form1()
		{
			if (components)
			{
				delete components;
			}
		}
	private: System::Windows::Forms::PictureBox^ pictureBox1;
	protected:
	private: System::Windows::Forms::GroupBox^ groupBox1;
	private: System::Windows::Forms::Button^ Set_Net;

	private: System::Windows::Forms::Label^ label1;
	private: System::Windows::Forms::ComboBox^ ClassCountBox;

	private: System::Windows::Forms::GroupBox^ groupBox2;
	private: System::Windows::Forms::Label^ label2;
	private: System::Windows::Forms::ComboBox^ ClassNoBox;

	private: System::Windows::Forms::Label^ label3;

	private:
	
		Bitmap^ decisionBitmap = nullptr;
		bool showDecisionMap = false;
		bool showSeparatorLine = false; 
	
		float* mnistTrainSamples = nullptr;
		float* mnistTrainTargets = nullptr;
		int    mnistTrainCount = 0;

		float* mnistTestSamples = nullptr;
		float* mnistTestTargets = nullptr;
		int    mnistTestCount = 0;
		
		bool useAE = true;       
		int  aeInputDim = 784;     
		int  aeCodeDim = 64;      

		float* AE_W1 = nullptr; 
		float* AE_b1 = nullptr;

		float* AE_W2 = nullptr; 
		float* AE_b2 = nullptr;
        
		float* AE_vW1 = nullptr;
		float* AE_vB1 = nullptr;
		float* AE_vW2 = nullptr;
		float* AE_vB2 = nullptr;
	
		float* AE_code = nullptr;   
		float* AE_recon = nullptr; 
		float* AE_deltaCode = nullptr; 
		float* AE_deltaOut = nullptr;

		float* trainMean = nullptr;
		float* trainStd = nullptr;

		int  class_count = 0, numSample = 0, inputDim = 2;
		float* Samples, * targets, * Weights, * bias;
		
		int numLayers = 0;

		int* layerSizes = nullptr;
		float** weights = nullptr;
		float** biases = nullptr;

		float** vWeights = nullptr;
		float** vBiases = nullptr;

		float** layerOutputs = nullptr;
		float** layerDeltas = nullptr;

		int    R_hidden_count = 8;  

		float* R_W1;   
		float* R_b1;  
		float* R_W2;  
		float* R_b2;

		float* R_vW1;
		float* R_vB1;
		float* R_vW2;
		float* R_vB2;



	private: System::Windows::Forms::MenuStrip^ menuStrip1;
	private: System::Windows::Forms::ToolStripMenuItem^ fileToolStripMenuItem;
	private: System::Windows::Forms::ToolStripMenuItem^ readDataToolStripMenuItem;
	private: System::Windows::Forms::OpenFileDialog^ openFileDialog1;
	private: System::Windows::Forms::TextBox^ textBox1;
	private: System::Windows::Forms::ToolStripMenuItem^ saveDataToolStripMenuItem;
	private: System::Windows::Forms::SaveFileDialog^ saveFileDialog1;
	private: System::Windows::Forms::ToolStripMenuItem^ processToolStripMenuItem;
	private: System::Windows::Forms::ToolStripMenuItem^ trainingToolStripMenuItem;
	private: System::Windows::Forms::ToolStripMenuItem^ testingToolStripMenuItem;
	private: System::Windows::Forms::PictureBox^ pictureBox2;
	private: System::Windows::Forms::ToolStripMenuItem^ regressionToolStripMenuItem;
	private: System::Windows::Forms::Label^ hiddenLabel;
	private: System::Windows::Forms::TextBox^ hiddenNeuronBox;
	private: System::Windows::Forms::GroupBox^ groupBoxTrain;
	private: System::Windows::Forms::TextBox^ txtEpoch;
	private: System::Windows::Forms::Label^ labelEpoch;


	private: System::Windows::Forms::Label^ labelMomentum;

	private: System::Windows::Forms::TextBox^ txtEta;
	private: System::Windows::Forms::Label^ labelEta;
	private: System::Windows::Forms::TextBox^ txtMomentum;
	private: System::Windows::Forms::ToolStripMenuItem^ mlpTrainingToolStripMenuItem;
	private: System::Windows::Forms::ToolStripMenuItem^ mlpTestingToolStripMenuItem;
	private: System::Windows::Forms::ToolStripMenuItem^ mLPRegressionToolStripMenuItem;
	private: System::Windows::Forms::TextBox^ txtHiddenLayerCount;
	private: System::Windows::Forms::Label^ labelNeuronsEach;

	private: System::Windows::Forms::Label^ labelHiddenLayerCount;
	private: System::Windows::Forms::TextBox^ txtNeuronsEachLayer;
    private: System::Windows::Forms::Label^ labelMaxError;
    private: System::Windows::Forms::TextBox^ txtMaxError;



    private: System::Windows::Forms::GroupBox^ groupBoxActivation;
    private: System::Windows::Forms::CheckBox^ chkSigmoid;
    private: System::Windows::Forms::CheckBox^ chkTanh;





		   /// </summary>
		   System::ComponentModel::Container^ components;

#pragma region Windows Form Designer generated code
		   /// <summary>
		   /// Erforderliche Methode für die Designerunterstützung.
		   /// Der Inhalt der Methode darf nicht mit dem Code-Editor geändert werden.
		   /// </summary>
		   void InitializeComponent(void)
		   {
			   this->pictureBox1 = (gcnew System::Windows::Forms::PictureBox());
			   this->groupBox1 = (gcnew System::Windows::Forms::GroupBox());
			   this->txtNeuronsEachLayer = (gcnew System::Windows::Forms::TextBox());
			   this->labelNeuronsEach = (gcnew System::Windows::Forms::Label());
			   this->labelHiddenLayerCount = (gcnew System::Windows::Forms::Label());
			   this->txtHiddenLayerCount = (gcnew System::Windows::Forms::TextBox());
			   this->hiddenNeuronBox = (gcnew System::Windows::Forms::TextBox());
			   this->hiddenLabel = (gcnew System::Windows::Forms::Label());
			   this->Set_Net = (gcnew System::Windows::Forms::Button());
			   this->label1 = (gcnew System::Windows::Forms::Label());
			   this->ClassCountBox = (gcnew System::Windows::Forms::ComboBox());
			   this->groupBox2 = (gcnew System::Windows::Forms::GroupBox());
			   this->label2 = (gcnew System::Windows::Forms::Label());
			   this->ClassNoBox = (gcnew System::Windows::Forms::ComboBox());
			   this->label3 = (gcnew System::Windows::Forms::Label());
			   this->menuStrip1 = (gcnew System::Windows::Forms::MenuStrip());
			   this->fileToolStripMenuItem = (gcnew System::Windows::Forms::ToolStripMenuItem());
			   this->readDataToolStripMenuItem = (gcnew System::Windows::Forms::ToolStripMenuItem());
			   this->saveDataToolStripMenuItem = (gcnew System::Windows::Forms::ToolStripMenuItem());
			   this->processToolStripMenuItem = (gcnew System::Windows::Forms::ToolStripMenuItem());
			   this->trainingToolStripMenuItem = (gcnew System::Windows::Forms::ToolStripMenuItem());
			   this->testingToolStripMenuItem = (gcnew System::Windows::Forms::ToolStripMenuItem());
			   this->regressionToolStripMenuItem = (gcnew System::Windows::Forms::ToolStripMenuItem());
			   this->mlpTrainingToolStripMenuItem = (gcnew System::Windows::Forms::ToolStripMenuItem());
			   this->mlpTestingToolStripMenuItem = (gcnew System::Windows::Forms::ToolStripMenuItem());
			   this->mLPRegressionToolStripMenuItem = (gcnew System::Windows::Forms::ToolStripMenuItem());
			   this->openFileDialog1 = (gcnew System::Windows::Forms::OpenFileDialog());
			   this->textBox1 = (gcnew System::Windows::Forms::TextBox());
			   this->saveFileDialog1 = (gcnew System::Windows::Forms::SaveFileDialog());
			   this->pictureBox2 = (gcnew System::Windows::Forms::PictureBox());
			   this->groupBoxTrain = (gcnew System::Windows::Forms::GroupBox());
			   this->txtMaxError = (gcnew System::Windows::Forms::TextBox());
			   this->labelMaxError = (gcnew System::Windows::Forms::Label());
			   this->txtMomentum = (gcnew System::Windows::Forms::TextBox());
			   this->labelMomentum = (gcnew System::Windows::Forms::Label());
			   this->txtEta = (gcnew System::Windows::Forms::TextBox());
			   this->labelEta = (gcnew System::Windows::Forms::Label());
			   this->txtEpoch = (gcnew System::Windows::Forms::TextBox());
			   this->labelEpoch = (gcnew System::Windows::Forms::Label());
			   this->groupBoxActivation = (gcnew System::Windows::Forms::GroupBox());
			   this->chkSigmoid = (gcnew System::Windows::Forms::CheckBox());
			   this->chkTanh = (gcnew System::Windows::Forms::CheckBox());
			   (cli::safe_cast<System::ComponentModel::ISupportInitialize^>(this->pictureBox1))->BeginInit();
			   this->groupBox1->SuspendLayout();
			   this->groupBox2->SuspendLayout();
			   this->menuStrip1->SuspendLayout();
			   (cli::safe_cast<System::ComponentModel::ISupportInitialize^>(this->pictureBox2))->BeginInit();
			   this->groupBoxTrain->SuspendLayout();
			   this->groupBoxActivation->SuspendLayout();
			   this->SuspendLayout();
			   // 
			   // pictureBox1
			   // 
			   this->pictureBox1->BackColor = System::Drawing::SystemColors::ButtonHighlight;
			   this->pictureBox1->Location = System::Drawing::Point(17, 43);
			   this->pictureBox1->Margin = System::Windows::Forms::Padding(4);
			   this->pictureBox1->Name = L"pictureBox1";
			   this->pictureBox1->Size = System::Drawing::Size(1014, 713);
			   this->pictureBox1->TabIndex = 0;
			   this->pictureBox1->TabStop = false;
			   this->pictureBox1->Paint += gcnew System::Windows::Forms::PaintEventHandler(this, &Form1::pictureBox1_Paint);
			   this->pictureBox1->MouseClick += gcnew System::Windows::Forms::MouseEventHandler(this, &Form1::pictureBox1_MouseClick);
			   // 
			   // groupBox1
			   // 
			   this->groupBox1->Controls->Add(this->txtNeuronsEachLayer);
			   this->groupBox1->Controls->Add(this->labelNeuronsEach);
			   this->groupBox1->Controls->Add(this->labelHiddenLayerCount);
			   this->groupBox1->Controls->Add(this->txtHiddenLayerCount);
			   this->groupBox1->Controls->Add(this->hiddenNeuronBox);
			   this->groupBox1->Controls->Add(this->hiddenLabel);
			   this->groupBox1->Controls->Add(this->Set_Net);
			   this->groupBox1->Controls->Add(this->label1);
			   this->groupBox1->Controls->Add(this->ClassCountBox);
			   this->groupBox1->Font = (gcnew System::Drawing::Font(L"Microsoft Sans Serif", 8.25F, System::Drawing::FontStyle::Bold, System::Drawing::GraphicsUnit::Point,
				   static_cast<System::Byte>(162)));
			   this->groupBox1->ForeColor = System::Drawing::SystemColors::ControlText;
			   this->groupBox1->Location = System::Drawing::Point(1050, 43);
			   this->groupBox1->Margin = System::Windows::Forms::Padding(4);
			   this->groupBox1->Name = L"groupBox1";
			   this->groupBox1->Padding = System::Windows::Forms::Padding(4);
			   this->groupBox1->Size = System::Drawing::Size(342, 197);
			   this->groupBox1->TabIndex = 1;
			   this->groupBox1->TabStop = false;
			   this->groupBox1->Text = L"Network Architecture";
			   // 
			   // txtNeuronsEachLayer
			   // 
			   this->txtNeuronsEachLayer->Location = System::Drawing::Point(184, 122);
			   this->txtNeuronsEachLayer->Name = L"txtNeuronsEachLayer";
			   this->txtNeuronsEachLayer->Size = System::Drawing::Size(150, 23);
			   this->txtNeuronsEachLayer->TabIndex = 8;
			   this->txtNeuronsEachLayer->Text = L"12 16 8";
			   // 
			   // labelNeuronsEach
			   // 
			   this->labelNeuronsEach->AutoSize = true;
			   this->labelNeuronsEach->Location = System::Drawing::Point(10, 122);
			   this->labelNeuronsEach->Name = L"labelNeuronsEach";
			   this->labelNeuronsEach->Size = System::Drawing::Size(168, 17);
			   this->labelNeuronsEach->TabIndex = 7;
			   this->labelNeuronsEach->Text = L"Neurons in each layer";
			   // 
			   // labelHiddenLayerCount
			   // 
			   this->labelHiddenLayerCount->AutoSize = true;
			   this->labelHiddenLayerCount->Location = System::Drawing::Point(7, 95);
			   this->labelHiddenLayerCount->Name = L"labelHiddenLayerCount";
			   this->labelHiddenLayerCount->Size = System::Drawing::Size(152, 17);
			   this->labelHiddenLayerCount->TabIndex = 6;
			   this->labelHiddenLayerCount->Text = L"Hidden Layer Count";
			   // 
			   // txtHiddenLayerCount
			   // 
			   this->txtHiddenLayerCount->Location = System::Drawing::Point(166, 89);
			   this->txtHiddenLayerCount->Name = L"txtHiddenLayerCount";
			   this->txtHiddenLayerCount->Size = System::Drawing::Size(100, 23);
			   this->txtHiddenLayerCount->TabIndex = 5;
			   this->txtHiddenLayerCount->Text = L"2";
			   // 
			   // hiddenNeuronBox
			   // 
			   this->hiddenNeuronBox->Location = System::Drawing::Point(127, 60);
			   this->hiddenNeuronBox->Name = L"hiddenNeuronBox";
			   this->hiddenNeuronBox->Size = System::Drawing::Size(110, 23);
			   this->hiddenNeuronBox->TabIndex = 4;
			   this->hiddenNeuronBox->Text = L"12";
			   // 
			   // hiddenLabel
			   // 
			   this->hiddenLabel->AutoSize = true;
			   this->hiddenLabel->Location = System::Drawing::Point(7, 63);
			   this->hiddenLabel->Name = L"hiddenLabel";
			   this->hiddenLabel->Size = System::Drawing::Size(117, 17);
			   this->hiddenLabel->TabIndex = 3;
			   this->hiddenLabel->Text = L"Hidden Neuron";
			   this->hiddenLabel->Click += gcnew System::EventHandler(this, &Form1::label4_Click);
			   // 
			   // Set_Net
			   // 
			   this->Set_Net->Location = System::Drawing::Point(8, 153);
			   this->Set_Net->Margin = System::Windows::Forms::Padding(4);
			   this->Set_Net->Name = L"Set_Net";
			   this->Set_Net->Size = System::Drawing::Size(175, 41);
			   this->Set_Net->TabIndex = 2;
			   this->Set_Net->Text = L"Network Setting";
			   this->Set_Net->UseVisualStyleBackColor = true;
			   this->Set_Net->Click += gcnew System::EventHandler(this, &Form1::Set_Net_Click);
			   // 
			   // label1
			   // 
			   this->label1->AutoSize = true;
			   this->label1->Location = System::Drawing::Point(7, 31);
			   this->label1->Margin = System::Windows::Forms::Padding(4, 0, 4, 0);
			   this->label1->Name = L"label1";
			   this->label1->Size = System::Drawing::Size(88, 17);
			   this->label1->TabIndex = 1;
			   this->label1->Text = L"Sınıf Sayısı";
			   // 
			   // ClassCountBox
			   // 
			   this->ClassCountBox->FormattingEnabled = true;
			   this->ClassCountBox->Items->AddRange(gcnew cli::array< System::Object^  >(7) { L"2", L"3", L"4", L"5", L"6", L"7", L"10" });
			   this->ClassCountBox->Location = System::Drawing::Point(127, 31);
			   this->ClassCountBox->Margin = System::Windows::Forms::Padding(4);
			   this->ClassCountBox->Name = L"ClassCountBox";
			   this->ClassCountBox->Size = System::Drawing::Size(108, 25);
			   this->ClassCountBox->TabIndex = 0;
			   this->ClassCountBox->Text = L"2";
			   this->ClassCountBox->SelectedIndexChanged += gcnew System::EventHandler(this, &Form1::ClassCountBox_SelectedIndexChanged);
			   // 
			   // groupBox2
			   // 
			   this->groupBox2->Controls->Add(this->label2);
			   this->groupBox2->Controls->Add(this->ClassNoBox);
			   this->groupBox2->Font = (gcnew System::Drawing::Font(L"Microsoft Sans Serif", 8.25F, System::Drawing::FontStyle::Bold, System::Drawing::GraphicsUnit::Point,
				   static_cast<System::Byte>(162)));
			   this->groupBox2->Location = System::Drawing::Point(1050, 259);
			   this->groupBox2->Margin = System::Windows::Forms::Padding(4);
			   this->groupBox2->Name = L"groupBox2";
			   this->groupBox2->Padding = System::Windows::Forms::Padding(4);
			   this->groupBox2->Size = System::Drawing::Size(253, 75);
			   this->groupBox2->TabIndex = 2;
			   this->groupBox2->TabStop = false;
			   this->groupBox2->Text = L"Data Collection";
			   // 
			   // label2
			   // 
			   this->label2->AutoSize = true;
			   this->label2->Location = System::Drawing::Point(8, 20);
			   this->label2->Margin = System::Windows::Forms::Padding(4, 0, 4, 0);
			   this->label2->Name = L"label2";
			   this->label2->Size = System::Drawing::Size(102, 17);
			   this->label2->TabIndex = 1;
			   this->label2->Text = L"Örnek Etiketi";
			   // 
			   // ClassNoBox
			   // 
			   this->ClassNoBox->FormattingEnabled = true;
			   this->ClassNoBox->Items->AddRange(gcnew cli::array< System::Object^  >(9) {
				   L"1", L"2", L"3", L"4", L"5", L"6", L"7", L"8",
					   L"9"
			   });
			   this->ClassNoBox->Location = System::Drawing::Point(8, 42);
			   this->ClassNoBox->Margin = System::Windows::Forms::Padding(4);
			   this->ClassNoBox->Name = L"ClassNoBox";
			   this->ClassNoBox->Size = System::Drawing::Size(99, 25);
			   this->ClassNoBox->TabIndex = 0;
			   this->ClassNoBox->Text = L"1";
			   // 
			   // label3
			   // 
			   this->label3->AutoSize = true;
			   this->label3->Location = System::Drawing::Point(1047, 384);
			   this->label3->Margin = System::Windows::Forms::Padding(4, 0, 4, 0);
			   this->label3->Name = L"label3";
			   this->label3->Size = System::Drawing::Size(44, 16);
			   this->label3->TabIndex = 3;
			   this->label3->Text = L"label3";
			   // 
			   // menuStrip1
			   // 
			   this->menuStrip1->ImageScalingSize = System::Drawing::Size(20, 20);
			   this->menuStrip1->Items->AddRange(gcnew cli::array< System::Windows::Forms::ToolStripItem^  >(2) {
				   this->fileToolStripMenuItem,
					   this->processToolStripMenuItem
			   });
			   this->menuStrip1->Location = System::Drawing::Point(0, 0);
			   this->menuStrip1->Name = L"menuStrip1";
			   this->menuStrip1->Size = System::Drawing::Size(1924, 28);
			   this->menuStrip1->TabIndex = 4;
			   this->menuStrip1->Text = L"menuStrip1";
			   // 
			   // fileToolStripMenuItem
			   // 
			   this->fileToolStripMenuItem->DropDownItems->AddRange(gcnew cli::array< System::Windows::Forms::ToolStripItem^  >(2) {
				   this->readDataToolStripMenuItem,
					   this->saveDataToolStripMenuItem
			   });
			   this->fileToolStripMenuItem->Name = L"fileToolStripMenuItem";
			   this->fileToolStripMenuItem->Size = System::Drawing::Size(46, 24);
			   this->fileToolStripMenuItem->Text = L"File";
			   // 
			   // readDataToolStripMenuItem
			   // 
			   this->readDataToolStripMenuItem->Name = L"readDataToolStripMenuItem";
			   this->readDataToolStripMenuItem->Size = System::Drawing::Size(164, 26);
			   this->readDataToolStripMenuItem->Text = L"Read_Data";
			   this->readDataToolStripMenuItem->Click += gcnew System::EventHandler(this, &Form1::readDataToolStripMenuItem_Click);
			   // 
			   // saveDataToolStripMenuItem
			   // 
			   this->saveDataToolStripMenuItem->Name = L"saveDataToolStripMenuItem";
			   this->saveDataToolStripMenuItem->Size = System::Drawing::Size(164, 26);
			   this->saveDataToolStripMenuItem->Text = L"Save_Data";
			   this->saveDataToolStripMenuItem->Click += gcnew System::EventHandler(this, &Form1::saveDataToolStripMenuItem_Click);
			   // 
			   // processToolStripMenuItem
			   // 
			   this->processToolStripMenuItem->DropDownItems->AddRange(gcnew cli::array< System::Windows::Forms::ToolStripItem^  >(6) {
				   this->trainingToolStripMenuItem,
					   this->testingToolStripMenuItem, this->regressionToolStripMenuItem, this->mlpTrainingToolStripMenuItem, this->mlpTestingToolStripMenuItem,
					   this->mLPRegressionToolStripMenuItem
			   });
			   this->processToolStripMenuItem->Name = L"processToolStripMenuItem";
			   this->processToolStripMenuItem->Size = System::Drawing::Size(72, 24);
			   this->processToolStripMenuItem->Text = L"Process";
			   // 
			   // trainingToolStripMenuItem
			   // 
			   this->trainingToolStripMenuItem->Name = L"trainingToolStripMenuItem";
			   this->trainingToolStripMenuItem->Size = System::Drawing::Size(198, 26);
			   this->trainingToolStripMenuItem->Text = L"Training";
			   this->trainingToolStripMenuItem->Click += gcnew System::EventHandler(this, &Form1::trainingToolStripMenuItem_Click);
			   // 
			   // testingToolStripMenuItem
			   // 
			   this->testingToolStripMenuItem->Name = L"testingToolStripMenuItem";
			   this->testingToolStripMenuItem->Size = System::Drawing::Size(198, 26);
			   this->testingToolStripMenuItem->Text = L"Testing";
			   this->testingToolStripMenuItem->Click += gcnew System::EventHandler(this, &Form1::testingToolStripMenuItem_Click);
			   // 
			   // regressionToolStripMenuItem
			   // 
			   this->regressionToolStripMenuItem->Name = L"regressionToolStripMenuItem";
			   this->regressionToolStripMenuItem->Size = System::Drawing::Size(198, 26);
			   this->regressionToolStripMenuItem->Text = L"Regression";
			   this->regressionToolStripMenuItem->Click += gcnew System::EventHandler(this, &Form1::regressionToolStripMenuItem_Click);
			   // 
			   // mlpTrainingToolStripMenuItem
			   // 
			   this->mlpTrainingToolStripMenuItem->Name = L"mlpTrainingToolStripMenuItem";
			   this->mlpTrainingToolStripMenuItem->Size = System::Drawing::Size(198, 26);
			   this->mlpTrainingToolStripMenuItem->Text = L"MLP_Training";
			   this->mlpTrainingToolStripMenuItem->Click += gcnew System::EventHandler(this, &Form1::mlpTrainingToolStripMenuItem_Click);
			   // 
			   // mlpTestingToolStripMenuItem
			   // 
			   this->mlpTestingToolStripMenuItem->Name = L"mlpTestingToolStripMenuItem";
			   this->mlpTestingToolStripMenuItem->Size = System::Drawing::Size(198, 26);
			   this->mlpTestingToolStripMenuItem->Text = L"MLP_Testing";
			   this->mlpTestingToolStripMenuItem->Click += gcnew System::EventHandler(this, &Form1::mlpTestingToolStripMenuItem_Click);
			   // 
			   // mLPRegressionToolStripMenuItem
			   // 
			   this->mLPRegressionToolStripMenuItem->Name = L"mLPRegressionToolStripMenuItem";
			   this->mLPRegressionToolStripMenuItem->Size = System::Drawing::Size(198, 26);
			   this->mLPRegressionToolStripMenuItem->Text = L"MLP_Regression";
			   this->mLPRegressionToolStripMenuItem->Click += gcnew System::EventHandler(this, &Form1::mLPRegressionToolStripMenuItem_Click);
			   // 
			   // openFileDialog1
			   // 
			   this->openFileDialog1->FileName = L"openFileDialog1";
			   // 
			   // textBox1
			   // 
			   this->textBox1->Location = System::Drawing::Point(1049, 414);
			   this->textBox1->Margin = System::Windows::Forms::Padding(4);
			   this->textBox1->Multiline = true;
			   this->textBox1->Name = L"textBox1";
			   this->textBox1->Size = System::Drawing::Size(254, 253);
			   this->textBox1->TabIndex = 5;
			   // 
			   // pictureBox2
			   // 
			   this->pictureBox2->BackColor = System::Drawing::Color::White;
			   this->pictureBox2->Location = System::Drawing::Point(1325, 458);
			   this->pictureBox2->Name = L"pictureBox2";
			   this->pictureBox2->Size = System::Drawing::Size(228, 209);
			   this->pictureBox2->TabIndex = 6;
			   this->pictureBox2->TabStop = false;
			   // 
			   // groupBoxTrain
			   // 
			   this->groupBoxTrain->Controls->Add(this->txtMaxError);
			   this->groupBoxTrain->Controls->Add(this->labelMaxError);
			   this->groupBoxTrain->Controls->Add(this->txtMomentum);
			   this->groupBoxTrain->Controls->Add(this->labelMomentum);
			   this->groupBoxTrain->Controls->Add(this->txtEta);
			   this->groupBoxTrain->Controls->Add(this->labelEta);
			   this->groupBoxTrain->Controls->Add(this->txtEpoch);
			   this->groupBoxTrain->Controls->Add(this->labelEpoch);
			   this->groupBoxTrain->Font = (gcnew System::Drawing::Font(L"Microsoft Sans Serif", 8.25F, System::Drawing::FontStyle::Bold));
			   this->groupBoxTrain->ForeColor = System::Drawing::SystemColors::ControlText;
			   this->groupBoxTrain->Location = System::Drawing::Point(1399, 43);
			   this->groupBoxTrain->Name = L"groupBoxTrain";
			   this->groupBoxTrain->Size = System::Drawing::Size(204, 145);
			   this->groupBoxTrain->TabIndex = 7;
			   this->groupBoxTrain->TabStop = false;
			   this->groupBoxTrain->Text = L"Training Parameters";
			   this->groupBoxTrain->Enter += gcnew System::EventHandler(this, &Form1::groupBoxTrain_Enter);
			   // 
			   // txtMaxError
			   // 
			   this->txtMaxError->Location = System::Drawing::Point(91, 19);
			   this->txtMaxError->Name = L"txtMaxError";
			   this->txtMaxError->Size = System::Drawing::Size(100, 23);
			   this->txtMaxError->TabIndex = 7;
			   this->txtMaxError->Text = L"0,01";
			   // 
			   // labelMaxError
			   // 
			   this->labelMaxError->AutoSize = true;
			   this->labelMaxError->Location = System::Drawing::Point(7, 22);
			   this->labelMaxError->Name = L"labelMaxError";
			   this->labelMaxError->Size = System::Drawing::Size(78, 17);
			   this->labelMaxError->TabIndex = 6;
			   this->labelMaxError->Text = L"Max Error";
			   // 
			   // txtMomentum
			   // 
			   this->txtMomentum->Location = System::Drawing::Point(91, 111);
			   this->txtMomentum->Name = L"txtMomentum";
			   this->txtMomentum->Size = System::Drawing::Size(100, 23);
			   this->txtMomentum->TabIndex = 5;
			   this->txtMomentum->Text = L"0.9";
			   // 
			   // labelMomentum
			   // 
			   this->labelMomentum->AutoSize = true;
			   this->labelMomentum->Location = System::Drawing::Point(7, 113);
			   this->labelMomentum->Name = L"labelMomentum";
			   this->labelMomentum->Size = System::Drawing::Size(85, 17);
			   this->labelMomentum->TabIndex = 4;
			   this->labelMomentum->Text = L"Momentum";
			   // 
			   // txtEta
			   // 
			   this->txtEta->Location = System::Drawing::Point(93, 77);
			   this->txtEta->Name = L"txtEta";
			   this->txtEta->Size = System::Drawing::Size(98, 23);
			   this->txtEta->TabIndex = 3;
			   this->txtEta->Text = L"0.01";
			   // 
			   // labelEta
			   // 
			   this->labelEta->AutoSize = true;
			   this->labelEta->Location = System::Drawing::Point(7, 80);
			   this->labelEta->Name = L"labelEta";
			   this->labelEta->Size = System::Drawing::Size(32, 17);
			   this->labelEta->TabIndex = 2;
			   this->labelEta->Text = L"Eta";
			   // 
			   // txtEpoch
			   // 
			   this->txtEpoch->Location = System::Drawing::Point(91, 45);
			   this->txtEpoch->Name = L"txtEpoch";
			   this->txtEpoch->Size = System::Drawing::Size(100, 23);
			   this->txtEpoch->TabIndex = 1;
			   this->txtEpoch->Text = L"200";
			   // 
			   // labelEpoch
			   // 
			   this->labelEpoch->AutoSize = true;
			   this->labelEpoch->Location = System::Drawing::Point(7, 51);
			   this->labelEpoch->Name = L"labelEpoch";
			   this->labelEpoch->Size = System::Drawing::Size(61, 17);
			   this->labelEpoch->TabIndex = 0;
			   this->labelEpoch->Text = L"Epochs";
			   // 
			   // groupBoxActivation
			   // 
			   this->groupBoxActivation->Controls->Add(this->chkSigmoid);
			   this->groupBoxActivation->Controls->Add(this->chkTanh);
			   this->groupBoxActivation->Font = (gcnew System::Drawing::Font(L"Microsoft Sans Serif", 8.25F, System::Drawing::FontStyle::Bold));
			   this->groupBoxActivation->Location = System::Drawing::Point(1637, 46);
			   this->groupBoxActivation->Name = L"groupBoxActivation";
			   this->groupBoxActivation->Size = System::Drawing::Size(191, 109);
			   this->groupBoxActivation->TabIndex = 8;
			   this->groupBoxActivation->TabStop = false;
			   this->groupBoxActivation->Text = L"Activation Functions";
			   // 
			   // chkSigmoid
			   // 
			   this->chkSigmoid->AutoSize = true;
			   this->chkSigmoid->Checked = true;
			   this->chkSigmoid->CheckState = System::Windows::Forms::CheckState::Checked;
			   this->chkSigmoid->Location = System::Drawing::Point(8, 51);
			   this->chkSigmoid->Name = L"chkSigmoid";
			   this->chkSigmoid->Size = System::Drawing::Size(95, 21);
			   this->chkSigmoid->TabIndex = 1;
			   this->chkSigmoid->Text = L"SIGMOID";
			   this->chkSigmoid->UseVisualStyleBackColor = true;
			   this->chkSigmoid->CheckedChanged += gcnew System::EventHandler(this, &Form1::chkSigmoid_CheckedChanged);
			   // 
			   // chkTanh
			   // 
			   this->chkTanh->AutoSize = true;
			   this->chkTanh->Location = System::Drawing::Point(8, 24);
			   this->chkTanh->Name = L"chkTanh";
			   this->chkTanh->Size = System::Drawing::Size(72, 21);
			   this->chkTanh->TabIndex = 0;
			   this->chkTanh->Text = L"TANH";
			   this->chkTanh->UseVisualStyleBackColor = true;
			   this->chkTanh->CheckedChanged += gcnew System::EventHandler(this, &Form1::chkTanh_CheckedChanged);
			   // 
			   // Form1
			   // 
			   this->AutoScaleDimensions = System::Drawing::SizeF(8, 16);
			   this->AutoScaleMode = System::Windows::Forms::AutoScaleMode::Font;
			   this->ClientSize = System::Drawing::Size(1924, 779);
			   this->Controls->Add(this->groupBoxActivation);
			   this->Controls->Add(this->groupBoxTrain);
			   this->Controls->Add(this->pictureBox2);
			   this->Controls->Add(this->textBox1);
			   this->Controls->Add(this->label3);
			   this->Controls->Add(this->groupBox2);
			   this->Controls->Add(this->groupBox1);
			   this->Controls->Add(this->pictureBox1);
			   this->Controls->Add(this->menuStrip1);
			   this->MainMenuStrip = this->menuStrip1;
			   this->Margin = System::Windows::Forms::Padding(4);
			   this->Name = L"Form1";
			   this->Text = L"Form1";
			   this->WindowState = System::Windows::Forms::FormWindowState::Maximized;
			   (cli::safe_cast<System::ComponentModel::ISupportInitialize^>(this->pictureBox1))->EndInit();
			   this->groupBox1->ResumeLayout(false);
			   this->groupBox1->PerformLayout();
			   this->groupBox2->ResumeLayout(false);
			   this->groupBox2->PerformLayout();
			   this->menuStrip1->ResumeLayout(false);
			   this->menuStrip1->PerformLayout();
			   (cli::safe_cast<System::ComponentModel::ISupportInitialize^>(this->pictureBox2))->EndInit();
			   this->groupBoxTrain->ResumeLayout(false);
			   this->groupBoxTrain->PerformLayout();
			   this->groupBoxActivation->ResumeLayout(false);
			   this->groupBoxActivation->PerformLayout();
			   this->ResumeLayout(false);
			   this->PerformLayout();

		   }
		   void draw_sample(int temp_x, int temp_y, int label) {
			   Pen^ pen;
			   switch (label) {
			   case 0: pen = gcnew Pen(Color::Blue, 3.0f); break;
			   case 1: pen = gcnew Pen(Color::Red, 3.0f); break;
			   case 2: pen = gcnew Pen(Color::Black, 3.0f); break;
			   case 3: pen = gcnew Pen(Color::Green, 3.0f); break;
			   case 4: pen = gcnew Pen(Color::Yellow, 3.0f); break;
			   case 5: pen = gcnew Pen(Color::Orange, 3.0f); break;
			   default: pen = gcnew Pen(Color::YellowGreen, 3.0f);
			   }//switch
			   pictureBox1->CreateGraphics()->DrawLine(pen, temp_x - 5, temp_y, temp_x + 5, temp_y);
			   pictureBox1->CreateGraphics()->DrawLine(pen, temp_x, temp_y - 5, temp_x, temp_y + 5);
		   }//draw_sample

		  

		   void draw_error_graph(float* errorHistory, int epochCount)
		   {
			   if (epochCount <= 0) return;
			   if (pictureBox2->Width <= 0 || pictureBox2->Height <= 0) return;

			   int w = pictureBox2->Width;
			   int h = pictureBox2->Height;

			   Bitmap^ bmp = gcnew Bitmap(w, h);
			   Graphics^ g = Graphics::FromImage(bmp);

			   g->Clear(Color::White);
			   g->SmoothingMode = System::Drawing::Drawing2D::SmoothingMode::HighQuality;

			   int marginLeft = 40;
			   int marginRight = 20;
			   int marginTop = 25;
			   int marginBottom = 35;

			   int plotW = w - marginLeft - marginRight;
			   int plotH = h - marginTop - marginBottom;
			   if (plotW <= 0 || plotH <= 0) return;

			   float maxErr = 0.0f;
			   for (int i = 0; i < epochCount; i++)
				   if (errorHistory[i] > maxErr)
					   maxErr = errorHistory[i];

			   if (maxErr < 1e-6f) maxErr = 1.0f;

			   Pen^ axisPen = gcnew Pen(Color::Black, 1.5f);
			   Pen^ gridPen = gcnew Pen(Color::LightGray, 1.0f);
			   Pen^ curvePen = gcnew Pen(Color::Red, 2.0f);
			   Brush^ textBr = gcnew SolidBrush(Color::Black);
			   Brush^ fillBr = gcnew SolidBrush(Color::FromArgb(40, Color::Red));
			   System::Drawing::Font^ font = gcnew System::Drawing::Font("Microsoft Sans Serif", 7);

			   Rectangle plotRect(marginLeft, marginTop, plotW, plotH);
			   g->DrawRectangle(axisPen, plotRect);

			   int gridRows = 5;
			   int gridCols = 5;
			
			   for (int r = 0; r <= gridRows; r++) {
				   float val = maxErr * (float)(gridRows - r) / (float)gridRows;
				   int y = marginTop + r * plotH / gridRows;
				   g->DrawString(val.ToString("0.###"), font, textBr, 5.0f, (float)(y - 7));
			   }

		
			   for (int c = 0; c <= gridCols; c++) {
				   int val = (epochCount - 1) * c / gridCols;
				   int x = marginLeft + c * plotW / gridCols;
				   g->DrawString(val.ToString(), font, textBr, (float)(x - 6), (float)(marginTop + plotH + 15));
			   }

			   
			   for (int r = 1; r < gridRows; r++) {
				   int y = marginTop + r * plotH / gridRows;
				   g->DrawLine(gridPen, marginLeft, y, marginLeft + plotW, y);
			   }
			   for (int c = 1; c < gridCols; c++) {
				   int x = marginLeft + c * plotW / gridCols;
				   g->DrawLine(gridPen, x, marginTop, x, marginTop + plotH);
			   }

			   if (epochCount >= 2) {
				   cli::array<Point>^ pts = gcnew cli::array<Point>(epochCount);

				   for (int i = 0; i < epochCount; i++) {
					   float err = errorHistory[i];

					   float xf = (float)marginLeft +
						   (float)plotW * (float)i / (float)(epochCount - 1);

					   float yf = (float)marginTop +
						   (float)plotH * (1.0f - err / maxErr);

					   pts[i] = Point((int)xf, (int)yf);
				   }

				   cli::array<Point>^ poly = gcnew cli::array<Point>(epochCount + 2);
				   for (int i = 0; i < epochCount; i++)
					   poly[i] = pts[i];

				   poly[epochCount] = Point(pts[epochCount - 1].X, marginTop + plotH);
				   poly[epochCount + 1] = Point(pts[0].X, marginTop + plotH);

				   g->FillPolygon(fillBr, poly);

				 
				   g->DrawLines(curvePen, pts);
			   }

			   
			   float lastErr = errorHistory[epochCount - 1];
			   System::String^ title =
				   "Cycles: " + System::Convert::ToString(epochCount) +
				   "  Error: " + System::Convert::ToString(lastErr);

			   g->DrawString(title, font, textBr,
				   (float)marginLeft, (float)5);

			  
			   g->DrawString("Epoch", font, textBr,
				   (float)(marginLeft + plotW / 2 - 15), (float)(marginTop + plotH + 5));

			   g->DrawString("Error", font, textBr,
				   5.0f, (float)(marginTop + plotH / 2 - 10));

			   pictureBox2->Image = bmp;
		   }

		   float ParseFloatInvariant(String^ s)
		   {
			   if (s == nullptr) return 0.0f;
			   s = s->Trim()->Replace(",", "."); 
			   return (float)Double::Parse(s, CultureInfo::InvariantCulture);
		   }
		   bool EnsureMNISTLoaded()
		   {
			   if (mnistTrainSamples != nullptr && mnistTestSamples != nullptr)
				   return true;

			   const char* trImg = "MNIST_convert/train-images.idx3-ubyte";
			   const char* trLab = "MNIST_convert/train-labels.idx1-ubyte";
			   const char* teImg = "MNIST_convert/t10k-images.idx3-ubyte";
			   const char* teLab = "MNIST_convert/t10k-labels.idx1-ubyte";

			   float* trS = nullptr;
			   float* trT = nullptr;
			   int    trC = 0;

			   float* teS = nullptr;
			   float* teT = nullptr;
			   int    teC = 0;

			   if (!BuildBalancedMNISTSubset(trImg, trLab, 100, trS, trT, trC))
			   {
				   MessageBox::Show("MNIST TRAIN yuklenemedi!");
				   return false;
			   }

			   if (!BuildBalancedMNISTSubset(teImg, teLab, 10, teS, teT, teC))
			   {

				   delete[] trS;
				   delete[] trT;

				   MessageBox::Show("MNIST TEST yuklenemedi!");
				   return false;
			   }

		
			   mnistTrainSamples = trS;
			   mnistTrainTargets = trT;
			   mnistTrainCount = trC;

			   mnistTestSamples = teS;
			   mnistTestTargets = teT;
			   mnistTestCount = teC;

			   return true;
		   }

		   float act_sigmoid(float x) {
			   return 1.0f / (1.0f + (float)exp(-x));
		   }
		   
		   float act_linear(float x) {
			   return x;
		   }
		   float d_linear_from_y(float y) {
			   return 1.0f;
		   }


		   float d_act_from_y(float y) {
			
			   return y * (1.0f - y);
		   }
		
		   float act_tanh(float x) {
			   return (float)tanh(x);
		   }

		   float d_tanh_from_y(float y) {
			
			   return 1.0f - y * y;
		   }
		  
	
		   void compute_mean_std(float* a, int n, float& mean, float& std) {
			   mean = 0.0f;
			   for (int i = 0; i < n; i++)
				   mean += a[i];
			   mean /= (float)n;

			   float var = 0.0f;
			   for (int i = 0; i < n; i++) {
				   float d = a[i] - mean;
				   var += d * d;
			   }
			   var /= (float)n;

			   std = (float)sqrt(var);
			   if (std < 1e-6f) std = 1.0f;
		   }

		   float act_hidden(float x) {
	
			   if (chkTanh->Checked)
				   return act_tanh(x);
			   else
				   return act_sigmoid(x);
		   }

		   float d_act_hidden_from_y(float y) {
			   if (chkTanh->Checked)
				   return d_tanh_from_y(y);
			   else
				   return d_act_from_y(y);
		   }
	private: System::Void pictureBox1_MouseClick(System::Object^ sender, System::Windows::Forms::MouseEventArgs^ e)
	{
		if (class_count == 0) {
			MessageBox::Show("The Network Architecture should be firstly set up");
			return;
		}

		const int DIM = 2;
		inputDim = DIM;

		int temp_x = e->X;
		int temp_y = e->Y;

		float xLocal[DIM];
		xLocal[0] = (float)(temp_x - (pictureBox1->Width / 2));
		xLocal[1] = (float)((pictureBox1->Height / 2) - temp_y);

		int numLabel = System::Convert::ToInt32(ClassNoBox->Text);
		if (numLabel < 1 || numLabel > class_count) {
			MessageBox::Show("The class label must be between 1 and the maximum number of classes.");
			return;
		}

		int label = numLabel - 1;

		if (numSample == 0) {
			numSample = 1;
			Samples = new float[numSample * DIM];
			targets = new float[numSample];

			Samples[0] = xLocal[0];
			Samples[1] = xLocal[1];
			targets[0] = (float)label;
		}
		else {
			numSample++;
			Samples = Add_Data(Samples, numSample, xLocal, DIM);
			targets = Add_Labels(targets, numSample, label);
		}

		draw_sample(temp_x, temp_y, label);
		label3->Text = "Samples Count: " + System::Convert::ToString(numSample);
		pictureBox1->Invalidate();
	}

	private: System::Void pictureBox1_Paint(
		System::Object^ sender,
		System::Windows::Forms::PaintEventArgs^ e)
	{
		if (inputDim != 2) return;

		if (showDecisionMap && decisionBitmap != nullptr) {
			e->Graphics->DrawImage(decisionBitmap, 0, 0);
		}

		Pen^ pen = gcnew Pen(Color::Black, 3.0f);
		int cx = pictureBox1->Width / 2;
		int cy = pictureBox1->Height / 2;
		e->Graphics->DrawLine(pen, cx, 0, cx, pictureBox1->Height);
		e->Graphics->DrawLine(pen, 0, cy, pictureBox1->Width, cy);
		if (showSeparatorLine &&
			class_count == 2 &&
			Weights != nullptr &&
			bias != nullptr &&
			trainMean != nullptr &&
			trainStd != nullptr)
		{
			Pen^ linePen = gcnew Pen(Color::Red, 2.0f);

			int w = pictureBox1->Width;
			int h = pictureBox1->Height;

			float s0 = (fabs(trainStd[0]) < 1e-6f) ? 1.0f : trainStd[0];
			float s1 = (fabs(trainStd[1]) < 1e-6f) ? 1.0f : trainStd[1];

			bool hasPrev = false;
			int prevX = 0, prevY = 0;

			int step = 2;

			for (int col = 0; col < w; col += step) {
				int boundaryRow = -1;

				int prevClass = -1;

				for (int row = 0; row < h; row += step) {

					float x1 = (float)(col - cx);
					float x2 = (float)(cy - row);

		
					float xLocal[2];
					xLocal[0] = (x1 - trainMean[0]) / s0;
					xLocal[1] = (x2 - trainMean[1]) / s1;

					int curClass = Test_Forward(xLocal, Weights, bias, class_count, 2);

					if (prevClass != -1 && curClass != prevClass) {
						boundaryRow = row;
						break;
					}
					prevClass = curClass;
				}

				if (boundaryRow != -1) {
					if (!hasPrev) {
						hasPrev = true;
						prevX = col;
						prevY = boundaryRow;
					}
					else {
						e->Graphics->DrawLine(linePen, prevX, prevY, col, boundaryRow);
						prevX = col;
						prevY = boundaryRow;
					}
				}
				else {
				
					hasPrev = false;
				}
			}
		}

		for (int i = 0; i < numSample; i++) {
			Pen^ p;
			switch ((int)targets[i]) {
			case 0: p = gcnew Pen(Color::Blue, 3.0f); break;
			case 1: p = gcnew Pen(Color::Red, 3.0f); break;
			case 2: p = gcnew Pen(Color::Black, 3.0f); break;
			case 3: p = gcnew Pen(Color::Green, 3.0f); break;
			case 4: p = gcnew Pen(Color::Yellow, 3.0f); break;
			case 5: p = gcnew Pen(Color::Orange, 3.0f); break;
			default: p = gcnew Pen(Color::YellowGreen, 3.0f);
			}

			int px = (int)(Samples[i * inputDim + 0] + cx);
			int py = (int)(cy - Samples[i * inputDim + 1]);

			e->Graphics->DrawLine(p, px - 5, py, px + 5, py);
			e->Graphics->DrawLine(p, px, py - 5, px, py + 5);
		}
	}

	private: System::Void Set_Net_Click(System::Object^ sender, System::EventArgs^ e) {
		class_count = Convert::ToInt32(ClassCountBox->Text);
		inputDim = 2;

		Weights = init_array_random(class_count * inputDim);
		bias = init_array_random(class_count);

		Set_Net->Text = " Network is Ready : ";
	}//Set_Net

	private: System::Void readDataToolStripMenuItem_Click(System::Object^ sender, System::EventArgs^ e) {
		char** c = new char* [2];
		
		MessageBox::Show("Veri Kümesini Yükleyin");
		c[0] = "../Data/Samples.txt";
		c[1] = "../Data/weights.txt";
		std::ifstream file;
		int num, w, h, Dim, label;
		file.open(c[0]);
		if (file.is_open()) {
		
			file >> Dim >> w >> h >> num;
			textBox1->Text += "Dimension: " + Convert::ToString(Dim) + "- Width: " + Convert::ToString(w) + " - Height: " + Convert::ToString(h) + " - Number of Class: " + Convert::ToString(num) + "\r\n";
		
			class_count = num;
			inputDim = Dim;
			Weights = new float[class_count * inputDim];
			bias = new float[class_count];
			numSample = 0;
			float xTemp[2];
			while (true)

			{
				if (numSample == 0) { 
					numSample = 1;
					Samples = new float[inputDim]; targets = new float[numSample];
					for (int i = 0; i < inputDim; i++)
						file >> Samples[i];
					file >> targets[0];
				}
				else {

					for (int i = 0; i < inputDim; i++)
						file >> xTemp[i];
					if (file.fail()) break;

					file >> label;
					if (!file.eof()) {
						numSample++;
						Samples = Add_Data(Samples, numSample, xTemp, inputDim);

						targets = Add_Labels(targets, numSample, label);
					}
				}
			} 
			file.close();
			for (int i = 0; i < numSample; i++) {
				draw_sample(Samples[i * inputDim] + w, h - Samples[i * inputDim + 1], targets[i]);
				for (int j = 0; j < inputDim; j++)
					textBox1->Text += Convert::ToString(Samples[i * inputDim + j]) + " ";
				textBox1->Text += Convert::ToString(targets[i]) + "\r\n";
			}
			//draw_sample(temp_x, temp_y, label);
			label3->Text = "Samples Count: " + System::Convert::ToString(numSample);
			MessageBox::Show("Dosya basari ile okundu");
		}//file.is_open
		else MessageBox::Show("Dosya acilamadi");
		//Get weights
		int Layer;
		file.open(c[1]);
		if (file.is_open()) {
			file >> Layer >> Dim >> num;
			class_count = num;
			inputDim = Dim;
			Weights = new float[class_count * inputDim];
			bias = new float[class_count];
			textBox1->Text += "Layer: " + Convert::ToString(Layer) + " Dimension: " + Convert::ToString(Dim) + " numClass:" + Convert::ToString(num) + "\r\n";
			while (!file.eof())
			{
				for (int i = 0; i < class_count; i++)
					for (int j = 0; j < inputDim; j++)
						file >> Weights[i * inputDim + j];
				for (int i = 0; i < class_count; i++)
					file >> bias[i];
			}
			file.close();
		}//file.is_open
		delete[]c;
	}//Read_Data
	private: System::Void saveDataToolStripMenuItem_Click(System::Object^ sender, System::EventArgs^ e) {
		if (numSample != 0) {
			char** c = new char* [2];
			
			c[0] = "../Data/Samples.txt";
			c[1] = "../Data/weights.txt";
			std::ofstream ofs(c[0]);
			if (!ofs.bad()) {
				// Width,  Height, number of Class, data+label
				ofs << inputDim << " " << pictureBox1->Width / 2 << " " << pictureBox1->Height / 2 << " " << class_count << std::endl;
				for (int i = 0; i < numSample; i++) {
					for (int d = 0; d < inputDim; d++)
						ofs << Samples[i * inputDim + d] << " ";
					ofs << targets[i] << std::endl;
				}
				ofs.close();
			}
			else MessageBox::Show("Samples icin dosya acilamadi");
			std::ofstream file(c[1]);
			if (!file.bad()) {
			
				file << 1 << " " << inputDim << " " << class_count << std::endl;
				for (int k = 0; k < class_count * inputDim; k++)
					file << Weights[k] << " ";
				file << std::endl;
				for (int k = 0; k < class_count; k++)
					file << bias[k] << " ";
				file.close();
			}
			else MessageBox::Show("Weight icin dosya acilamadi");
			delete[]c;
		}
		else MessageBox::Show("At least one sample should be given");
	}
	private: System::Void trainingToolStripMenuItem_Click(System::Object^ sender, System::EventArgs^ e)
	{
		showSeparatorLine = true;
		showDecisionMap = false;   
		inputDim = 2;     
		pictureBox1->Invalidate();
		pictureBox1->Image = nullptr;
		if (decisionBitmap != nullptr) { delete decisionBitmap; decisionBitmap = nullptr; }

		if (numSample == 0) {
			MessageBox::Show("Önce örnek toplaman gerekiyor.");
			return;
		}
		if (class_count == 0) {
			MessageBox::Show("Önce 'Network Setting' ile sinir ağını ayarlamalısın.");
			return;
		}

		int   maxEpoch = 50;
		float eta = 0.01f;

		float* mean = new float[inputDim];
		float* std = new float[inputDim];
		Z_Score_Parameters(Samples, numSample, inputDim, mean, std);
		if (trainMean) delete[] trainMean;
		if (trainStd)  delete[] trainStd;

		trainMean = new float[inputDim];
		trainStd = new float[inputDim];

		for (int i = 0; i < inputDim; i++) {
			trainMean[i] = mean[i];
			trainStd[i] = std[i];
		}
        float* errorHistory = new float[maxEpoch];

		textBox1->Text += "TRAINING BASLADI\r\n";

		float xLocal[2];

		for (int epoch = 0; epoch < maxEpoch; epoch++) {

			int wrong = 0;

			for (int i = 0; i < numSample; i++) {
				for (int d = 0; d < inputDim; d++) {
					xLocal[d] = (Samples[i * inputDim + d] - mean[d]) / std[d];
				}

				int trueLabel = (int)targets[i];
				int predicted = Test_Forward(xLocal, Weights, bias, class_count, inputDim);

				if (predicted != trueLabel) {
					wrong++;
					for (int d = 0; d < inputDim; d++) {
						Weights[trueLabel * inputDim + d] += eta * xLocal[d];
						Weights[predicted * inputDim + d] -= eta * xLocal[d];
					}
					bias[trueLabel] += eta;
					bias[predicted] -= eta;
				}
			}

			errorHistory[epoch] = (float)wrong / (float)numSample;

			textBox1->Text += "Epoch " + epoch +
				"  Error: " + System::Convert::ToString(errorHistory[epoch]) + "\r\n";
		}

		draw_error_graph(errorHistory, maxEpoch);
		pictureBox1->Invalidate();

		MessageBox::Show("Training tamamlandi.");

		delete[] mean;
		delete[] std;
		delete[] errorHistory;
		pictureBox1->Invalidate();

	}

private: System::Void testingToolStripMenuItem_Click(System::Object^ sender, System::EventArgs^ e)
{
	showSeparatorLine = false; 
	showDecisionMap = true;     
	pictureBox1->Invalidate();  

	float xLocal[2];

	if (numSample <= 0 || Samples == nullptr) {
		MessageBox::Show("Önce örnek toplamalısın.");
		return;
	}
	if (class_count <= 0 || Weights == nullptr || bias == nullptr) {
		MessageBox::Show("Önce Network Setting yapmalısın.");
		return;
	}
	if (trainMean == nullptr || trainStd == nullptr) {
		MessageBox::Show("Önce TRAINING yapmalısın (mean/std yok).");
		return;
	}
	float* mean = trainMean;
	float* std = trainStd;
    int w = pictureBox1->Width;
	int h = pictureBox1->Height;
	int cx = w / 2;
	int cy = h / 2;

	Bitmap^ surface = gcnew Bitmap(w, h);
	pictureBox1->Image = surface;

	Color c;
	int step = 2;

	for (int row = 0; row < h; row += step) {
		for (int col = 0; col < w; col += step) {
			float x1 = (float)(col - cx);
			float x2 = (float)(cy - row);

			float s0 = (fabs(std[0]) < 1e-6f) ? 1.0f : std[0];
			float s1 = (fabs(std[1]) < 1e-6f) ? 1.0f : std[1];

			xLocal[0] = (x1 - mean[0]) / s0;
			xLocal[1] = (x2 - mean[1]) / s1;

			int num = Test_Forward(xLocal, Weights, bias, class_count, 2);

			switch (num) {
			case 0: c = Color::FromArgb(255, 220, 220); break;
			case 1: c = Color::FromArgb(220, 220, 255); break;
			case 2: c = Color::FromArgb(220, 255, 220); break;
			case 3: c = Color::FromArgb(255, 255, 220); break;
			case 4: c = Color::FromArgb(255, 220, 255); break;
			default: c = Color::FromArgb(230, 230, 230); break;
			}

			surface->SetPixel(col, row, c);
			if (col + 1 < w) surface->SetPixel(col + 1, row, c);
			if (row + 1 < h) surface->SetPixel(col, row + 1, c);
			if (col + 1 < w && row + 1 < h) surface->SetPixel(col + 1, row + 1, c);
		}
	}
	Graphics^ g = Graphics::FromImage(surface);
	Pen^ axisPen = gcnew Pen(Color::Black, 3.0f);
	g->DrawLine(axisPen, cx, 0, cx, h);
	g->DrawLine(axisPen, 0, cy, w, cy);
	for (int i = 0; i < numSample; i++) {
		Pen^ pen;
		switch ((int)targets[i]) {
		case 0: pen = gcnew Pen(Color::Blue, 3.0f); break;
		case 1: pen = gcnew Pen(Color::Red, 3.0f); break;
		case 2: pen = gcnew Pen(Color::Black, 3.0f); break;
		case 3: pen = gcnew Pen(Color::Green, 3.0f); break;
		case 4: pen = gcnew Pen(Color::Yellow, 3.0f); break;
		case 5: pen = gcnew Pen(Color::Orange, 3.0f); break;
		default: pen = gcnew Pen(Color::YellowGreen, 3.0f); break;
		}

		int temp_x = (int)Samples[i * 2 + 0] + cx;
		int temp_y = cy - (int)Samples[i * 2 + 1];

		g->DrawLine(pen, temp_x - 5, temp_y, temp_x + 5, temp_y);
		g->DrawLine(pen, temp_x, temp_y - 5, temp_x, temp_y + 5);
	}
   
}
	private: System::Void regressionToolStripMenuItem_Click(System::Object^ sender, System::EventArgs^ e) {
		if (numSample < 2) {
			MessageBox::Show("Regression icin en az iki nokta vermelisin.");
			return;
		}
		int N = numSample;
		float sumX = 0.0f, sumY = 0.0f, sumXX = 0.0f, sumXY = 0.0f;

		for (int i = 0; i < N; i++) {
			float x = Samples[i * inputDim];
			float y = Samples[i * inputDim + 1];

			sumX += x;
			sumY += y;
			sumXX += x * x;
			sumXY += x * y;
		}

		float denom = (float)N * sumXX - sumX * sumX;
		if (denom == 0.0f) {
			MessageBox::Show("Noktalar uygun dagilmamis, dogru hesaplanamiyor.");
			return;
		}
		float a = ((float)N * sumXY - sumX * sumY) / denom;
		float b = (sumY - a * sumX) / (float)N;
		float mse = 0.0f;
		for (int i = 0; i < N; i++) {
			float x = Samples[i * inputDim];
			float y = Samples[i * inputDim + 1];
			float y_hat = a * x + b;
			float e = y - y_hat;
			mse += e * e;
		}
		mse /= (float)N;
		textBox1->Text += "REGRESSION BASLADI\r\n";
		textBox1->Text += "y = " + System::Convert::ToString(a) +
			" * x + " + System::Convert::ToString(b) +
			"   MSE: " + System::Convert::ToString(mse) + "\r\n";
		int w = pictureBox1->Width;
		int h = pictureBox1->Height;
		int cx = w / 2;
		int cy = h / 2;

		Bitmap^ surface = gcnew Bitmap(w, h);
		Graphics^ g = Graphics::FromImage(surface);
		g->Clear(Color::White);
		Pen^ axisPen = gcnew Pen(Color::Black, 2.0f);
		g->DrawLine(axisPen, cx, 0, cx, h); 
		g->DrawLine(axisPen, 0, cy, w, cy); 
		float x_left = -(float)w / 2.0f;
		float x_right = (float)w / 2.0f;
		float y_left = a * x_left + b;
		float y_right = a * x_right + b;

		int sx1 = (int)(x_left + cx);
		int sy1 = (int)(cy - y_left);
		int sx2 = (int)(x_right + cx);
		int sy2 = (int)(cy - y_right);

		Pen^ linePen = gcnew Pen(Color::Red, 2.0f);
		g->DrawLine(linePen, sx1, sy1, sx2, sy2);

		Pen^ pSample = gcnew Pen(Color::Blue, 2.0f);
		for (int i = 0; i < N; i++) {
			float x = Samples[i * inputDim];
			float y = Samples[i * inputDim + 1];

			int sx = (int)(x + cx);
			int sy = (int)(cy - y);

			g->DrawLine(pSample, sx - 4, sy, sx + 4, sy);
			g->DrawLine(pSample, sx, sy - 4, sx, sy + 4);
		}
        pictureBox1->Image = surface;
	}
    private: System::Void ClassCountBox_SelectedIndexChanged(System::Object^ sender, System::EventArgs^ e) {
	}
	private: System::Void label4_Click(System::Object^ sender, System::EventArgs^ e) {
	}
			private: System::Void chkTanh_CheckedChanged(System::Object^ sender, System::EventArgs^ e) {
				if (chkTanh->Checked) {
					chkSigmoid->Checked = false;
				}
				else {
					if (!chkSigmoid->Checked)
						chkSigmoid->Checked = true;
				}
			}

	private: System::Void chkSigmoid_CheckedChanged(System::Object^ sender, System::EventArgs^ e) {
		if (chkSigmoid->Checked) {
			chkTanh->Checked = false;
		}
		else {
			if (!chkTanh->Checked)
				chkTanh->Checked = true;
		}
	}

	private: System::Void mlpTrainingToolStripMenuItem_Click(
		System::Object^ sender, System::EventArgs^ e)
	{
		textBox1->Text += "MLP TRAINING BASLADI\r\n";

		if (numSample == 0 || Samples == nullptr)
		{
			if (class_count == 10)
			{
				if (!EnsureMNISTLoaded()) return;

				inputDim = 784;
				numSample = mnistTrainCount;

				Samples = mnistTrainSamples;
				targets = mnistTrainTargets;

				textBox1->Text += "MNIST TRAIN yuklendi: "
					+ Convert::ToString(numSample) + " ornek\r\n";
			}
			else
			{
				MessageBox::Show("MNIST icin sinif sayisini 10 sec!");
				return;
			}
		}

		if (class_count == 0) {
			MessageBox::Show("Önce Network Setting yapmalısın.");
			return;
		}

		int   maxEpoch = System::Convert::ToInt32(txtEpoch->Text);
		float eta = ParseFloatInvariant(txtEta->Text);
		float momentum = ParseFloatInvariant(txtMomentum->Text);
		float maxError = ParseFloatInvariant(txtMaxError->Text);

		if (maxEpoch <= 0) maxEpoch = 200;
		if (eta <= 0) eta = 0.01f;

		float* mean = new float[inputDim];
		float* std = new float[inputDim];
		Z_Score_Parameters(Samples, numSample, inputDim, mean, std);

		if (trainMean) delete[] trainMean;
		if (trainStd)  delete[] trainStd;

		trainMean = new float[inputDim];
		trainStd = new float[inputDim];

		for (int d = 0; d < inputDim; d++) {
			trainMean[d] = mean[d];
			trainStd[d] = (fabs(std[d]) < 1e-6f) ? 1.0f : std[d];
		}

		textBox1->Text += "mean0=" + Convert::ToString(trainMean[0]) +
			" std0=" + Convert::ToString(trainStd[0]) + "\r\n";
		textBox1->Text += "mean1=" + Convert::ToString(trainMean[1]) +
			" std1=" + Convert::ToString(trainStd[1]) + "\r\n";
	
		if (class_count == 10 && inputDim == 784 && useAE)
		{
			textBox1->Text += "AE TRAINING BASLADI\r\n";

			InitAE();

			int aeEpoch = 30; 
			float* aeErr = new float[aeEpoch];

			for (int ep = 0; ep < aeEpoch; ep++) {
				float aeMSE = TrainAE_OneEpoch(Samples, numSample, trainMean, trainStd, eta, momentum);
				aeErr[ep] = aeMSE;

				textBox1->Text += "AE Epoch " + Convert::ToString(ep) + "  MSE: " + Convert::ToString(aeMSE) + "\r\n";
				Application::DoEvents();
			}

			draw_error_graph(aeErr, aeEpoch);

			delete[] aeErr;

			inputDim = aeCodeDim;

			textBox1->Text += "AE bitti. Encoder output dim = " + Convert::ToString(inputDim) + "\r\n";
		}

		InitializeNetworkStructure();

		float* errorHistory = new float[maxEpoch];
		for (int i = 0; i < maxEpoch; i++) errorHistory[i] = 0.0f;

		int outIdx = numLayers - 1;
		int epochDone = 0;

		for (int epoch = 0; epoch < maxEpoch; epoch++) {

			int wrong = 0;
			float mseSum = 0.0f;

			for (int n = 0; n < numSample; n++) {

				if (class_count == 10 && useAE && aeInputDim == 784 &&
					trainMean != nullptr && trainStd != nullptr && AE_W1 != nullptr)
				{
					float* x = new float[aeInputDim];
					for (int d = 0; d < aeInputDim; d++)
						x[d] = (Samples[n * 784 + d] - trainMean[d]) / trainStd[d];

					AE_Encode(x, layerOutputs[0]);
					delete[] x;
				}
				else
				{
					for (int d = 0; d < inputDim; d++) {
						layerOutputs[0][d] =
							(Samples[n * inputDim + d] - trainMean[d]) / trainStd[d];
					}
				}
				for (int li = 0; li < numLayers - 1; li++) {
					int n_in = layerSizes[li];
					int n_out = layerSizes[li + 1];
					bool isOut = (li == numLayers - 2);

					for (int j = 0; j < n_out; j++) {
						float net = biases[li][j];
						for (int k = 0; k < n_in; k++)
							net += weights[li][j * n_in + k] * layerOutputs[li][k];

						layerOutputs[li + 1][j] = isOut ? act_sigmoid(net) : act_hidden(net);
					}
				}
				int trueLabel = (int)targets[n];
				int pred = 0;
				float maxVal = layerOutputs[outIdx][0];
				for (int k = 1; k < class_count; k++) {
					if (layerOutputs[outIdx][k] > maxVal) {
						maxVal = layerOutputs[outIdx][k];
						pred = k;
					}
				}
				if (pred != trueLabel) wrong++;
				for (int k = 0; k < class_count; k++) {
					float t = (k == trueLabel) ? 1.0f : 0.0f;
					float y = layerOutputs[outIdx][k];
					float e = (y - t);
					mseSum += 0.5f * e * e;
				}
				for (int k = 0; k < class_count; k++) {
					float t = (k == trueLabel) ? 1.0f : 0.0f;
					float y = layerOutputs[outIdx][k];
					layerDeltas[outIdx][k] = (y - t);
				}
				for (int li = numLayers - 2; li > 0; li--) {
					int n_cur = layerSizes[li];
					int n_next = layerSizes[li + 1];

					for (int j = 0; j < n_cur; j++) {
						float sum = 0.0f;
						for (int k = 0; k < n_next; k++)
							sum += weights[li][k * n_cur + j] * layerDeltas[li + 1][k];

						layerDeltas[li][j] =
							sum * d_act_hidden_from_y(layerOutputs[li][j]);
					}
				}
				for (int li = 0; li < numLayers - 1; li++) {
					int n_in = layerSizes[li];
					int n_out = layerSizes[li + 1];

					for (int j = 0; j < n_out; j++) {

						float grad_b = layerDeltas[li + 1][j];
						vBiases[li][j] = momentum * vBiases[li][j] - eta * grad_b;
						biases[li][j] += vBiases[li][j];

						for (int k = 0; k < n_in; k++) {
							int idx = j * n_in + k;
							float grad_w = layerDeltas[li + 1][j] * layerOutputs[li][k];

							vWeights[li][idx] = momentum * vWeights[li][idx] - eta * grad_w;
							weights[li][idx] += vWeights[li][idx];
						}
					}
				}
			}
			float classErr = (float)wrong / (float)numSample;
			float mse = mseSum / (float)(numSample * class_count);
			errorHistory[epoch] = mse;
			epochDone = epoch + 1;
			textBox1->Text += "Epoch " + Convert::ToString(epoch) +
				"  WrongRate: " + Convert::ToString(classErr) +
				"  MSE: " + Convert::ToString(mse) + "\r\n";
			Application::DoEvents();

			if (mse <= maxError) break;
		}

		draw_error_graph(errorHistory, epochDone);
		MessageBox::Show("MLP Training TAMAMLANDI");

		delete[] mean;
		delete[] std;
		delete[] errorHistory;
	}

   private: System::Void mlpTestingToolStripMenuItem_Click(System::Object^ sender, System::EventArgs^ e)
   {
	   if (class_count == 10)

	   {
		   if (!EnsureMNISTLoaded()) return;
		   if (numLayers <= 0 || layerOutputs == nullptr || weights == nullptr || biases == nullptr) {
			   MessageBox::Show("Once MLP_Training must be done (network not initialized).");
			   return;
		   }


		   int correct = 0;
		   int outIdx = numLayers - 1;

		   if (trainMean == nullptr || trainStd == nullptr) {
			   MessageBox::Show("Once MLP_Training must be done (mean/std not found).");
			   return;
		   }

		   bool aeActive = (useAE && AE_W1 != nullptr && layerSizes != nullptr && layerSizes[0] == aeCodeDim);

		   float* xNorm = new float[784];


		   for (int n = 0; n < mnistTestCount; n++)
		   {

			   if (aeActive) {

				   for (int d = 0; d < 784; d++) {
					   float s = (fabs(trainStd[d]) < 1e-6f) ? 1.0f : trainStd[d];
					   xNorm[d] = (mnistTestSamples[n * 784 + d] - trainMean[d]) / s;
				   }
				   AE_Encode(xNorm, layerOutputs[0]);
			   }
			   else {

				   for (int d = 0; d < layerSizes[0]; d++) {
					   float s = (fabs(trainStd[d]) < 1e-6f) ? 1.0f : trainStd[d];
					   layerOutputs[0][d] = (mnistTestSamples[n * 784 + d] - trainMean[d]) / s;
				   }
			   }
			   for (int li = 0; li < numLayers - 1; li++)
			   {
				   int n_in = layerSizes[li];
				   int n_out = layerSizes[li + 1];
				   bool isOut = (li == numLayers - 2);

				   for (int j = 0; j < n_out; j++)
				   {
					   float net = biases[li][j];
					   for (int k = 0; k < n_in; k++)
						   net += weights[li][j * n_in + k] * layerOutputs[li][k];

					   layerOutputs[li + 1][j] =
						   isOut ? act_sigmoid(net) : act_hidden(net);
				   }
			   }

			   int pred = 0;
			   float maxv = layerOutputs[outIdx][0];
			   for (int k = 1; k < 10; k++)
				   if (layerOutputs[outIdx][k] > maxv)
				   {
					   maxv = layerOutputs[outIdx][k];
					   pred = k;
				   }

			   if (pred == (int)mnistTestTargets[n])
				   correct++;
		   }

		   float acc = (float)correct / (float)mnistTestCount;
		   MessageBox::Show("MNIST TEST Accuracy = " + Convert::ToString(acc));
		   delete[] xNorm;
		   return;
	   }
	   if (trainMean == nullptr || trainStd == nullptr) {
		   MessageBox::Show("Önce MLP_Training çalıştır (mean/std yok).");
		   return;
	   }

	   float* mean = trainMean;
	   float* std = trainStd;

	   int w = pictureBox1->Width;
	   int h = pictureBox1->Height;
	   int cx = w / 2;
	   int cy = h / 2;

	   if (decisionBitmap != nullptr) delete decisionBitmap;
	   decisionBitmap = gcnew Bitmap(w, h);
	   showDecisionMap = true;

	   int step = 2;
	   Color c;

	   for (int row = 0; row < h; row += step) {
		   for (int col = 0; col < w; col += step) {

			   float x1 = (float)(col - cx);
			   float x2 = (float)(cy - row);

			   layerOutputs[0][0] = (x1 - mean[0]) / std[0];
			   layerOutputs[0][1] = (x2 - mean[1]) / std[1];

			   for (int li = 0; li < numLayers - 1; li++) {
				   int n_in = layerSizes[li];
				   int n_out = layerSizes[li + 1];
				   bool isOut = (li == numLayers - 2);

				   for (int j = 0; j < n_out; j++) {
					   float net = biases[li][j];
					   for (int k = 0; k < n_in; k++)
						   net += weights[li][j * n_in + k] * layerOutputs[li][k];

					   layerOutputs[li + 1][j] = isOut ? act_sigmoid(net) : act_hidden(net);
				   }
			   }

			   int outIdx = numLayers - 1;
			   int pred = 0;
			   float maxVal = layerOutputs[outIdx][0];
			   for (int k = 1; k < class_count; k++) {
				   if (layerOutputs[outIdx][k] > maxVal) {
					   maxVal = layerOutputs[outIdx][k];
					   pred = k;
				   }
			   }

			   switch (pred) {
			   case 0: c = Color::FromArgb(70, 255, 0, 0); break;
			   case 1: c = Color::FromArgb(70, 0, 0, 255); break;
			   case 2: c = Color::FromArgb(70, 0, 255, 0); break;
			   default: c = Color::FromArgb(70, 200, 200, 200); break;
			   }

			   decisionBitmap->SetPixel(col, row, c);
			   if (col + 1 < w) decisionBitmap->SetPixel(col + 1, row, c);
			   if (row + 1 < h) decisionBitmap->SetPixel(col, row + 1, c);
			   if (col + 1 < w && row + 1 < h) decisionBitmap->SetPixel(col + 1, row + 1, c);
		   }
	   }

	   pictureBox1->Invalidate();
   }

private: System::Void mLPRegressionToolStripMenuItem_Click(System::Object^ sender, System::EventArgs^ e)
{
	if (numSample < 2) {
		MessageBox::Show("MLP Regression icin en az iki nokta olmalı.");
		return;
	}

	int   maxEpoch = System::Convert::ToInt32(txtEpoch->Text);
	float eta = ParseFloatInvariant(txtEta->Text);
	float momentum = ParseFloatInvariant(txtMomentum->Text);
	float maxError = ParseFloatInvariant(txtMaxError->Text);
	int N = numSample;
	int inDim = 1;
	int outDim = 1;

	float* xs = new float[N];
	float* ys = new float[N];
	for (int i = 0; i < N; i++) {
		xs[i] = Samples[i * inputDim + 0]; 
		ys[i] = Samples[i * inputDim + 1]; 
	}

	float mean_x, std_x;
	float mean_y, std_y;
	compute_mean_std(xs, N, mean_x, std_x);
	compute_mean_std(ys, N, mean_y, std_y);

	if (fabs(std_x) < 1e-6f) std_x = 1.0f;
	if (fabs(std_y) < 1e-6f) std_y = 1.0f;

	float* x_norm = new float[N];
	float* y_norm = new float[N];
	for (int i = 0; i < N; i++) {
		x_norm[i] = (xs[i] - mean_x) / std_x;
		y_norm[i] = (ys[i] - mean_y) / std_y;
	}

	String^ hiddenStr = txtNeuronsEachLayer->Text;
	hiddenStr = hiddenStr->Trim();
	array<wchar_t>^ seps = gcnew array<wchar_t>{ ' ', '\t', ',', ';' };
	array<String^>^ parts = hiddenStr->Split(seps, StringSplitOptions::RemoveEmptyEntries);

	int hiddenCount = (hiddenStr->Length == 0) ? 0 : parts->Length;

	int L = 2 + hiddenCount;
	int* sizes = new int[L];
	sizes[0] = inDim;
	for (int i = 0; i < hiddenCount; i++)
		sizes[i + 1] = System::Convert::ToInt32(parts[i]);
	sizes[L - 1] = outDim;

	float** W = new float* [L - 1];
	float** B = new float* [L - 1];
	float** vW = new float* [L - 1];
	float** vB = new float* [L - 1];

	for (int li = 0; li < L - 1; li++) {
		int rows = sizes[li + 1];
		int cols = sizes[li];
		int sz = rows * cols;

		W[li] = new float[sz];
		vW[li] = new float[sz];
		B[li] = new float[rows];
		vB[li] = new float[rows];

		float scale = 1.0f / (float)sqrt((float)cols);

		for (int k = 0; k < sz; k++) {
			W[li][k] = random_float() * scale;
			vW[li][k] = 0.0f;
		}
		for (int k = 0; k < rows; k++) {
			B[li][k] = 0.0f;
			vB[li][k] = 0.0f;
		}
	}

	float** A = new float* [L];
	float** D = new float* [L];
	for (int li = 0; li < L; li++) {
		A[li] = new float[sizes[li]];
		D[li] = new float[sizes[li]];
		for (int j = 0; j < sizes[li]; j++) { A[li][j] = 0.0f; D[li][j] = 0.0f; }
	}

	float* errorHistory = new float[maxEpoch];
	textBox1->Text += "MLP REGRESSION BASLADI\r\n";

	int usedEpoch = 0;

	for (int epoch = 0; epoch < maxEpoch; epoch++) {

		float mse_sum = 0.0f;

		for (int n = 0; n < N; n++) {

			A[0][0] = x_norm[n];

			for (int li = 0; li < L - 1; li++) {
				int n_in = sizes[li];
				int n_out = sizes[li + 1];
				bool isOut = (li == L - 2);

				for (int j = 0; j < n_out; j++) {
					float net = B[li][j];
					for (int k = 0; k < n_in; k++)
						net += W[li][j * n_in + k] * A[li][k];

					A[li + 1][j] = isOut ? net : act_hidden(net);
				}
			}

			float y_hat = A[L - 1][0];
			float y_true = y_norm[n];
			float e = (y_hat - y_true);
			mse_sum += e * e;

			D[L - 1][0] = e;

			for (int li = L - 2; li > 0; li--) {
				int n_cur = sizes[li];
				int n_next = sizes[li + 1];

				for (int j = 0; j < n_cur; j++) {
					float sum = 0.0f;
					for (int k = 0; k < n_next; k++)
						sum += W[li][k * n_cur + j] * D[li + 1][k];

					D[li][j] = sum * d_act_hidden_from_y(A[li][j]);
				}
			}

			for (int li = 0; li < L - 1; li++) {
				int n_in = sizes[li];
				int n_out = sizes[li + 1];

				for (int j = 0; j < n_out; j++) {
					float grad_b = D[li + 1][j];
					vB[li][j] = momentum * vB[li][j] - eta * grad_b;
					B[li][j] += vB[li][j];

					for (int k = 0; k < n_in; k++) {
						int idx = j * n_in + k;
						float grad_w = D[li + 1][j] * A[li][k];
						vW[li][idx] = momentum * vW[li][idx] - eta * grad_w;
						W[li][idx] += vW[li][idx];
					}
				}
			}
		}

		float mse = mse_sum / (float)N;
		errorHistory[epoch] = mse;
		usedEpoch = epoch + 1;

		textBox1->Text += "Reg Epoch " + epoch + "  MSE: " + System::Convert::ToString(mse) + "\r\n";
		if (mse <= maxError) break;
	}

	draw_error_graph(errorHistory, usedEpoch);
	int w = pictureBox1->Width;
	int h = pictureBox1->Height;
	int cx = w / 2;
	int cy = h / 2;

	Bitmap^ surface = gcnew Bitmap(w, h);
	Graphics^ g = Graphics::FromImage(surface);
	g->Clear(Color::White);

	Pen^ gridPen = gcnew Pen(Color::FromArgb(220, 220, 220), 1);
	int step = 50;
	for (int x = 0; x < w; x += step) g->DrawLine(gridPen, x, 0, x, h);
	for (int y = 0; y < h; y += step) g->DrawLine(gridPen, 0, y, w, y);

	Pen^ axisPen = gcnew Pen(Color::Black, 2.0f);
	g->DrawLine(axisPen, cx, 0, cx, h);
	g->DrawLine(axisPen, 0, cy, w, cy);

	Pen^ pPts = gcnew Pen(Color::Blue, 2.0f);
	for (int i = 0; i < N; i++) {
		int sx = (int)(xs[i] + cx);
		int sy = (int)(cy - ys[i]);
		g->DrawLine(pPts, sx - 4, sy, sx + 4, sy);
		g->DrawLine(pPts, sx, sy - 4, sx, sy + 4);
	}

	Pen^ pCurve = gcnew Pen(Color::Red, 2.0f);
	bool first = true;
	int prevx = 0, prevy = 0;

	for (float x_screen = -(float)w / 2.0f; x_screen <= (float)w / 2.0f; x_screen += 2.0f) {

		float xN = (x_screen - mean_x) / std_x;
		A[0][0] = xN;

		for (int li = 0; li < L - 1; li++) {
			int n_in = sizes[li];
			int n_out = sizes[li + 1];
			bool isOut = (li == L - 2);

			for (int j = 0; j < n_out; j++) {
				float net = B[li][j];
				for (int k = 0; k < n_in; k++)
					net += W[li][j * n_in + k] * A[li][k];

				A[li + 1][j] = isOut ? net : act_hidden(net);
			}
		}

		float y_hat_n = A[L - 1][0];
		float y_screen = y_hat_n * std_y + mean_y;

		int sx = (int)(x_screen + cx);
		int sy = (int)(cy - y_screen);

		if (!first) g->DrawLine(pCurve, prevx, prevy, sx, sy);
		first = false;
		prevx = sx; prevy = sy;
	}

	pictureBox1->Image = surface;

	MessageBox::Show("MLP Regression tamamlandi.");
	delete[] xs; delete[] ys; delete[] x_norm; delete[] y_norm;
	delete[] errorHistory;

	for (int li = 0; li < L; li++) { delete[] A[li]; delete[] D[li]; }
	delete[] A; delete[] D;

	for (int li = 0; li < L - 1; li++) {
		delete[] W[li]; delete[] B[li];
		delete[] vW[li]; delete[] vB[li];
	}
	delete[] W; delete[] B; delete[] vW; delete[] vB;
	delete[] sizes;
}

void FreeAE()
{
	if (AE_W1) delete[] AE_W1; AE_W1 = nullptr;
	if (AE_b1) delete[] AE_b1; AE_b1 = nullptr;
	if (AE_W2) delete[] AE_W2; AE_W2 = nullptr;
	if (AE_b2) delete[] AE_b2; AE_b2 = nullptr;

	if (AE_vW1) delete[] AE_vW1; AE_vW1 = nullptr;
	if (AE_vB1) delete[] AE_vB1; AE_vB1 = nullptr;
	if (AE_vW2) delete[] AE_vW2; AE_vW2 = nullptr;
	if (AE_vB2) delete[] AE_vB2; AE_vB2 = nullptr;

	if (AE_code) delete[] AE_code; AE_code = nullptr;
	if (AE_recon) delete[] AE_recon; AE_recon = nullptr;
	if (AE_deltaCode) delete[] AE_deltaCode; AE_deltaCode = nullptr;
	if (AE_deltaOut) delete[] AE_deltaOut; AE_deltaOut = nullptr;
}

void InitAE()
{
	FreeAE();

	AE_W1 = new float[aeCodeDim * aeInputDim];
	AE_b1 = new float[aeCodeDim];
	AE_W2 = new float[aeInputDim * aeCodeDim];
	AE_b2 = new float[aeInputDim];

	AE_vW1 = new float[aeCodeDim * aeInputDim];
	AE_vB1 = new float[aeCodeDim];
	AE_vW2 = new float[aeInputDim * aeCodeDim];
	AE_vB2 = new float[aeInputDim];

	AE_code = new float[aeCodeDim];
	AE_recon = new float[aeInputDim];
	AE_deltaCode = new float[aeCodeDim];
	AE_deltaOut = new float[aeInputDim];

	float s1 = 1.0f / (float)sqrt((float)aeInputDim);
	float s2 = 1.0f / (float)sqrt((float)aeCodeDim);

	for (int i = 0; i < aeCodeDim * aeInputDim; i++) { AE_W1[i] = random_float() * s1; AE_vW1[i] = 0.0f; }
	for (int i = 0; i < aeInputDim * aeCodeDim; i++) { AE_W2[i] = random_float() * s2; AE_vW2[i] = 0.0f; }

	for (int i = 0; i < aeCodeDim; i++) { AE_b1[i] = 0.0f; AE_vB1[i] = 0.0f; }
	for (int i = 0; i < aeInputDim; i++) { AE_b2[i] = 0.0f; AE_vB2[i] = 0.0f; }
}

void AE_Encode(const float* xNorm, float* outCode)
{
	for (int j = 0; j < aeCodeDim; j++) {
		float net = AE_b1[j];
		for (int k = 0; k < aeInputDim; k++)
			net += AE_W1[j * aeInputDim + k] * xNorm[k];

		outCode[j] = act_sigmoid(net);
	}
}

void AE_Decode(const float* code, float* outRecon)
{
	for (int p = 0; p < aeInputDim; p++) {
		float net = AE_b2[p];
		for (int j = 0; j < aeCodeDim; j++)
			net += AE_W2[p * aeCodeDim + j] * code[j];

		outRecon[p] = act_sigmoid(net);
	}
}

float TrainAE_OneEpoch(float* samples, int sampleCount, float* mean, float* std, float eta, float momentum)
{
	float mseSum = 0.0f;
	float* x = new float[aeInputDim];

	for (int n = 0; n < sampleCount; n++)
	{

		for (int k = 0; k < aeInputDim; k++) {
			float s = (fabs(std[k]) < 1e-6f) ? 1.0f : std[k];
			x[k] = (samples[n * aeInputDim + k] - mean[k]) / s;
		}
		AE_Encode(x, AE_code);
		AE_Decode(AE_code, AE_recon);
		for (int p = 0; p < aeInputDim; p++) {
			float t = x[p];
			float y = AE_recon[p];
			float e = (y - t);
			mseSum += 0.5f * e * e;
			AE_deltaOut[p] = e * d_act_from_y(y);
		}
		for (int j = 0; j < aeCodeDim; j++) {
			float sum = 0.0f;
			for (int p = 0; p < aeInputDim; p++)
				sum += AE_W2[p * aeCodeDim + j] * AE_deltaOut[p];

			AE_deltaCode[j] = sum * d_act_from_y(AE_code[j]);
		}
		for (int p = 0; p < aeInputDim; p++) {
			float gb = AE_deltaOut[p];
			AE_vB2[p] = momentum * AE_vB2[p] - eta * gb;
			AE_b2[p] += AE_vB2[p];

			for (int j = 0; j < aeCodeDim; j++) {
				int idx = p * aeCodeDim + j;
				float gw = AE_deltaOut[p] * AE_code[j];
				AE_vW2[idx] = momentum * AE_vW2[idx] - eta * gw;
				AE_W2[idx] += AE_vW2[idx];
			}
		}
		for (int j = 0; j < aeCodeDim; j++) {
			float gb = AE_deltaCode[j];
			AE_vB1[j] = momentum * AE_vB1[j] - eta * gb;
			AE_b1[j] += AE_vB1[j];

			for (int k = 0; k < aeInputDim; k++) {
				int idx = j * aeInputDim + k;
				float gw = AE_deltaCode[j] * x[k];
				AE_vW1[idx] = momentum * AE_vW1[idx] - eta * gw;
				AE_W1[idx] += AE_vW1[idx];
			}
		}
	}

	delete[] x;
	return mseSum / (float)sampleCount;
}

	float random_float() {
		return ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f; 
	}

	void FreeMLP()
	{
		if (weights) {
			for (int i = 0; i < numLayers - 1; i++)
				delete[] weights[i];
			delete[] weights;
			weights = nullptr;
		}

		if (biases) {
			for (int i = 0; i < numLayers - 1; i++)
				delete[] biases[i];
			delete[] biases;
			biases = nullptr;
		}

		if (vWeights) {
			for (int i = 0; i < numLayers - 1; i++)
				delete[] vWeights[i];
			delete[] vWeights;
			vWeights = nullptr;
		}

		if (vBiases) {
			for (int i = 0; i < numLayers - 1; i++)
				delete[] vBiases[i];
			delete[] vBiases;
			vBiases = nullptr;
		}
        if (layerOutputs) {
			for (int i = 0; i < numLayers; i++)
				delete[] layerOutputs[i];
			delete[] layerOutputs;
			layerOutputs = nullptr;
		}

		if (layerDeltas) {
			for (int i = 0; i < numLayers; i++)
				delete[] layerDeltas[i];
			delete[] layerDeltas;
			layerDeltas = nullptr;
		}
        if (layerSizes) {
			delete[] layerSizes;
			layerSizes = nullptr;
		}
numLayers = 0;
	}
        void InitializeNetworkStructure() {
		FreeMLP();
        String^ hiddenStr = txtNeuronsEachLayer->Text; 
		hiddenStr = hiddenStr->Trim();
		array<wchar_t>^ seps = gcnew array<wchar_t>{ ' ', '\t', ',', ';' };
		array<String^>^ parts =
			hiddenStr->Split(seps, StringSplitOptions::RemoveEmptyEntries);
        int hiddenLayerCount = (hiddenStr->Length == 0) ? 0 : parts->Length;
		if (hiddenStr == "") {
			hiddenLayerCount = 0;
		}
		numLayers = 2 + hiddenLayerCount;
		layerSizes = new int[numLayers];

		layerSizes[0] = inputDim;   
		for (int i = 0; i < hiddenLayerCount; i++) {
			layerSizes[i + 1] = System::Convert::ToInt32(parts[i]);
		}
		layerSizes[numLayers - 1] = class_count;

		weights = new float* [numLayers - 1];
		biases = new float* [numLayers - 1];
		vWeights = new float* [numLayers - 1];
		vBiases = new float* [numLayers - 1];
        layerOutputs = new float* [numLayers];
		layerDeltas = new float* [numLayers];
        for (int i = 0; i < numLayers; i++) {
			layerOutputs[i] = new float[layerSizes[i]];
			layerDeltas[i] = new float[layerSizes[i]];
			for (int j = 0; j < layerSizes[i]; j++) {
				layerOutputs[i][j] = 0.0f;
				layerDeltas[i][j] = 0.0f;
			}
            if (i < numLayers - 1) {
				int rows = layerSizes[i + 1];
				int cols = layerSizes[i];
				int size = rows * cols;

				weights[i] = new float[size];
				vWeights[i] = new float[size];
				biases[i] = new float[rows];
				vBiases[i] = new float[rows];
				for (int j = 0; j < size; j++) {
					weights[i][j] = random_float();
					vWeights[i][j] = 0.0f; 
				}
				for (int j = 0; j < rows; j++) {
					biases[i][j] = random_float();
					vBiases[i][j] = 0.0f;
				}
			}
		}
	}
private: System::Void groupBoxTrain_Enter(System::Object^ sender, System::EventArgs^ e) {
}
};
}