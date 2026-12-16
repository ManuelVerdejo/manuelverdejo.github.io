import React, { useState, useEffect, useMemo } from 'react';
import { LineChart, Line, BarChart, Bar, ScatterChart, Scatter, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, Cell, RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, Radar, ComposedChart, Area } from 'recharts';
import { AlertCircle, TrendingUp, Activity, Users, Shield, Zap, Info, Download, RefreshCw, Filter, Eye, Brain, Target } from 'lucide-react';

// ============================================================================
// COMPONENTE PRINCIPAL - DASHBOARD XAI AVANZADO
// ============================================================================

const XAIAuditDashboard = () => {
  const [selectedTab, setSelectedTab] = useState('overview');
  const [selectedPatient, setSelectedPatient] = useState('P-4001');
  const [whatIfValues, setWhatIfValues] = useState({
    age: 65,
    bloodPressure: 140,
    heartRate: 85,
    oxygenLevel: 95,
    labValue: 2.5
  });
  const [modelMetrics, setModelMetrics] = useState(null);
  const [fairnessMetrics, setFairnessMetrics] = useState(null);
  const [shapValues, setShapValues] = useState(null);
  const [counterfactuals, setCounterfactuals] = useState(null);

  // ============================================================================
  // DATOS SIMULADOS DEL MODELO Y MÉTRICAS
  // ============================================================================

  const generateModelMetrics = () => {
    return {
      tabnet: {
        auc: 0.89,
        precision: 0.84,
        recall: 0.87,
        f1Score: 0.855,
        fpr: 0.12,
        fnr: 0.13,
        accuracy: 0.86
      },
      xgboost: {
        auc: 0.85,
        precision: 0.81,
        recall: 0.83,
        f1Score: 0.82,
        fpr: 0.15,
        fnr: 0.17,
        accuracy: 0.82
      },
      logistic: {
        auc: 0.76,
        precision: 0.73,
        recall: 0.75,
        f1Score: 0.74,
        fpr: 0.22,
        fnr: 0.25,
        accuracy: 0.74
      }
    };
  };

  const generateFairnessMetrics = () => {
    return {
      demographicParity: {
        reference: 0.42,
        protected: 0.58,
        difference: 0.16,
        status: 'Sesgo Significativo'
      },
      equalOpportunity: {
        reference: 0.87,
        protected: 0.73,
        difference: 0.14,
        status: 'Sesgo Significativo'
      },
      equalizedOdds: {
        tprReference: 0.87,
        tprProtected: 0.73,
        fprReference: 0.11,
        fprProtected: 0.18,
        status: 'Sesgo Moderado'
      },
      subgroupFairness: [
        { group: 'Blanco_Joven', dp: 0.38, eop: 0.89, eo: 0.88 },
        { group: 'Blanco_Mayor', dp: 0.45, eop: 0.85, eo: 0.84 },
        { group: 'Negro_Joven', dp: 0.52, eop: 0.76, eo: 0.75 },
        { group: 'Negro_Mayor', dp: 0.63, eop: 0.71, eo: 0.69 },
        { group: 'Hispano_Joven', dp: 0.48, eop: 0.79, eo: 0.78 },
        { group: 'Hispano_Mayor', dp: 0.58, eop: 0.74, eo: 0.72 }
      ]
    };
  };

  const generateShapValues = (patient) => {
    const baseValues = {
      'P-4001': [
        { feature: 'Edad', value: 72, shap: 0.25, lime: 0.23, tabnet: 0.26 },
        { feature: 'Presión Arterial', value: 165, shap: 0.32, lime: 0.35, tabnet: 0.31 },
        { feature: 'Frecuencia Cardíaca', value: 105, shap: 0.18, lime: 0.16, tabnet: 0.19 },
        { feature: 'Nivel Oxígeno', value: 88, shap: 0.28, lime: 0.29, tabnet: 0.27 },
        { feature: 'Creatinina', value: 2.8, shap: 0.22, lime: 0.19, tabnet: 0.23 },
        { feature: 'Lactato', value: 4.2, shap: 0.31, lime: 0.33, tabnet: 0.30 },
        { feature: 'Leucocitos', value: 18000, shap: 0.15, lime: 0.14, tabnet: 0.16 },
        { feature: 'Plaquetas', value: 95000, shap: -0.08, lime: -0.09, tabnet: -0.07 }
      ],
      'P-4002': [
        { feature: 'Edad', value: 45, shap: -0.12, lime: -0.11, tabnet: -0.13 },
        { feature: 'Presión Arterial', value: 125, shap: -0.08, lime: -0.09, tabnet: -0.08 },
        { feature: 'Frecuencia Cardíaca', value: 75, shap: -0.05, lime: -0.04, tabnet: -0.06 },
        { feature: 'Nivel Oxígeno', value: 97, shap: -0.15, lime: -0.16, tabnet: -0.14 },
        { feature: 'Creatinina', value: 1.1, shap: -0.09, lime: -0.08, tabnet: -0.10 },
        { feature: 'Lactato', value: 1.5, shap: -0.11, lime: -0.12, tabnet: -0.10 },
        { feature: 'Leucocitos', value: 7500, shap: -0.06, lime: -0.05, tabnet: -0.07 },
        { feature: 'Plaquetas', value: 250000, shap: 0.03, lime: 0.04, tabnet: 0.03 }
      ]
    };
    return baseValues[patient] || baseValues['P-4001'];
  };

  const generateCounterfactuals = (patient) => {
    return [
      {
        id: 1,
        changes: [
          { feature: 'Nivel Oxígeno', from: 88, to: 95, delta: 7 },
          { feature: 'Presión Arterial', from: 165, to: 135, delta: -30 },
          { feature: 'Lactato', from: 4.2, to: 2.0, delta: -2.2 }
        ],
        predictedRisk: 0.32,
        recourse: 2.8,
        feasibility: 4.5,
        cfi: [
          { feature: 'Nivel Oxígeno', importance: 0.42 },
          { feature: 'Presión Arterial', importance: 0.35 },
          { feature: 'Lactato', importance: 0.23 }
        ]
      },
      {
        id: 2,
        changes: [
          { feature: 'Nivel Oxígeno', from: 88, to: 93, delta: 5 },
          { feature: 'Creatinina', from: 2.8, to: 1.5, delta: -1.3 },
          { feature: 'Lactato', from: 4.2, to: 2.5, delta: -1.7 },
          { feature: 'Frecuencia Cardíaca', from: 105, to: 85, delta: -20 }
        ],
        predictedRisk: 0.38,
        recourse: 3.2,
        feasibility: 3.8,
        cfi: [
          { feature: 'Nivel Oxígeno', importance: 0.35 },
          { feature: 'Creatinina', importance: 0.28 },
          { feature: 'Lactato', importance: 0.22 },
          { feature: 'Frecuencia Cardíaca', importance: 0.15 }
        ]
      },
      {
        id: 3,
        changes: [
          { feature: 'Presión Arterial', from: 165, to: 120, delta: -45 },
          { feature: 'Lactato', from: 4.2, to: 1.8, delta: -2.4 }
        ],
        predictedRisk: 0.41,
        recourse: 2.4,
        feasibility: 5.2,
        cfi: [
          { feature: 'Presión Arterial', importance: 0.58 },
          { feature: 'Lactato', importance: 0.42 }
        ]
      }
    ];
  };

  // Datos de calidad XAI
  const xaiQualityMetrics = [
    { method: 'LIME', fidelity: 0.79, stability: 0.68, signAgreement: 0.85 },
    { method: 'SHAP', fidelity: 0.92, stability: 0.89, signAgreement: 0.94 },
    { method: 'TabNet Masks', fidelity: 0.88, stability: 0.91, signAgreement: 0.92 }
  ];

  const featureAgreement = {
    limeShap: 0.76,
    shapTabnet: 0.84,
    limeTabnet: 0.71
  };

  // Curva ROC simulada
  const rocData = Array.from({ length: 20 }, (_, i) => {
    const fpr = i / 19;
    return {
      fpr: fpr,
      tpr: Math.min(1, fpr + 0.3 + Math.random() * 0.1),
      model: 'TabNet'
    };
  });

  // Importancia global de características
  const globalFeatureImportance = [
    { feature: 'Nivel Oxígeno', importance: 0.28, impact: 'Alto' },
    { feature: 'Presión Arterial', importance: 0.24, impact: 'Alto' },
    { feature: 'Lactato', importance: 0.19, impact: 'Alto' },
    { feature: 'Creatinina', importance: 0.15, impact: 'Medio' },
    { feature: 'Frecuencia Cardíaca', importance: 0.12, impact: 'Medio' },
    { feature: 'Edad', importance: 0.10, impact: 'Medio' },
    { feature: 'Leucocitos', importance: 0.08, impact: 'Bajo' },
    { feature: 'Plaquetas', importance: 0.05, impact: 'Bajo' }
  ];

  // Descomposición de sesgo por característica
  const biasDecomposition = [
    { feature: 'Código Postal', contribution: 0.35, type: 'Proxy' },
    { feature: 'Tipo Seguro', contribution: 0.28, type: 'Proxy' },
    { feature: 'Hospital Admisión', contribution: 0.18, type: 'Proxy' },
    { feature: 'Nivel Oxígeno', contribution: 0.12, type: 'Legítima' },
    { feature: 'Creatinina', contribution: 0.07, type: 'Legítima' }
  ];

  useEffect(() => {
    setModelMetrics(generateModelMetrics());
    setFairnessMetrics(generateFairnessMetrics());
    setShapValues(generateShapValues(selectedPatient));
    setCounterfactuals(generateCounterfactuals(selectedPatient));
  }, [selectedPatient]);

  // Calcular predicción basada en what-if
  const calculateWhatIfPrediction = useMemo(() => {
    const { age, bloodPressure, heartRate, oxygenLevel, labValue } = whatIfValues;
    const baseRisk = 0.85;
    const ageFactor = (age - 65) * 0.008;
    const bpFactor = (bloodPressure - 140) * 0.002;
    const hrFactor = (heartRate - 85) * 0.003;
    const o2Factor = (95 - oxygenLevel) * 0.015;
    const labFactor = (labValue - 2.5) * 0.05;
    
    const risk = Math.max(0, Math.min(1, baseRisk + ageFactor + bpFactor + hrFactor + o2Factor + labFactor));
    return risk;
  }, [whatIfValues]);

  // ============================================================================
  // COMPONENTES DE VISUALIZACIÓN
  // ============================================================================

  const MetricCard = ({ icon: Icon, title, value, subtitle, color, trend }) => (
    <div className="bg-white rounded-lg shadow-md p-4 border-l-4" style={{ borderLeftColor: color }}>
      <div className="flex items-start justify-between">
        <div className="flex-1">
          <div className="flex items-center gap-2 text-gray-600 text-sm mb-1">
            <Icon size={16} />
            <span>{title}</span>
          </div>
          <div className="text-2xl font-bold text-gray-800">{value}</div>
          {subtitle && <div className="text-sm text-gray-500 mt-1">{subtitle}</div>}
        </div>
        {trend && (
          <div className={`text-sm font-semibold ${trend > 0 ? 'text-green-600' : 'text-red-600'}`}>
            {trend > 0 ? '↑' : '↓'} {Math.abs(trend)}%
          </div>
        )}
      </div>
    </div>
  );

  const TabButton = ({ id, label, icon: Icon }) => (
    <button
      onClick={() => setSelectedTab(id)}
      className={`flex items-center gap-2 px-4 py-2 rounded-lg font-medium transition-all ${
        selectedTab === id
          ? 'bg-blue-600 text-white shadow-md'
          : 'bg-gray-100 text-gray-700 hover:bg-gray-200'
      }`}
    >
      <Icon size={18} />
      {label}
    </button>
  );

  // ============================================================================
  // VISTA GENERAL
  // ============================================================================

  const OverviewView = () => (
    <div className="space-y-6">
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        <MetricCard
          icon={TrendingUp}
          title="AUC Out-of-Sample"
          value="0.89"
          subtitle="TabNet"
          color="#3b82f6"
          trend={4.2}
        />
        <MetricCard
          icon={Activity}
          title="Fidelidad SHAP"
          value="0.92"
          subtitle="Alta Confiabilidad"
          color="#10b981"
        />
        <MetricCard
          icon={AlertCircle}
          title="Sesgo Detectado"
          value="0.16"
          subtitle="Paridad Demográfica"
          color="#ef4444"
          trend={-2.1}
        />
        <MetricCard
          icon={Shield}
          title="Estabilidad XAI"
          value="0.89"
          subtitle="SHAP"
          color="#8b5cf6"
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white rounded-lg shadow-md p-6">
          <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
            <TrendingUp size={20} />
            Comparación de Modelos (AUC)
          </h3>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={Object.entries(modelMetrics || {}).map(([model, metrics]) => ({
              model: model.toUpperCase(),
              auc: metrics.auc,
              precision: metrics.precision,
              recall: metrics.recall
            }))}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="model" />
              <YAxis domain={[0, 1]} />
              <Tooltip />
              <Legend />
              <Bar dataKey="auc" fill="#3b82f6" name="AUC" />
              <Bar dataKey="precision" fill="#10b981" name="Precisión" />
              <Bar dataKey="recall" fill="#f59e0b" name="Recall" />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="bg-white rounded-lg shadow-md p-6">
          <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
            <Activity size={20} />
            Curva ROC - TabNet
          </h3>
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={rocData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="fpr" label={{ value: 'Tasa Falsos Positivos', position: 'insideBottom', offset: -5 }} />
              <YAxis label={{ value: 'Tasa Verdaderos Positivos', angle: -90, position: 'insideLeft' }} />
              <Tooltip />
              <Line type="monotone" dataKey="tpr" stroke="#3b82f6" strokeWidth={2} dot={false} />
              <Line type="monotone" data={[{fpr: 0, tpr: 0}, {fpr: 1, tpr: 1}]} dataKey="tpr" stroke="#ef4444" strokeDasharray="5 5" dot={false} />
            </LineChart>
          </ResponsiveContainer>
          <p className="text-sm text-gray-600 mt-2 text-center">AUC = 0.89 (Excelente)</p>
        </div>
      </div>

      <div className="bg-white rounded-lg shadow-md p-6">
        <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
          <Brain size={20} />
          Importancia Global de Características
        </h3>
        <ResponsiveContainer width="100%" height={350}>
          <BarChart data={globalFeatureImportance} layout="vertical">
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis type="number" domain={[0, 0.3]} />
            <YAxis dataKey="feature" type="category" width={150} />
            <Tooltip />
            <Bar dataKey="importance" fill="#3b82f6">
              {globalFeatureImportance.map((entry, index) => (
                <Cell key={`cell-${index}`} fill={entry.impact === 'Alto' ? '#ef4444' : entry.impact === 'Medio' ? '#f59e0b' : '#10b981'} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="bg-white rounded-lg shadow-md p-6">
        <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
          <Zap size={20} />
          Calidad de Explicaciones XAI
        </h3>
        <ResponsiveContainer width="100%" height={300}>
          <RadarChart data={xaiQualityMetrics}>
            <PolarGrid />
            <PolarAngleAxis dataKey="method" />
            <PolarRadiusAxis domain={[0, 1]} />
            <Radar name="Fidelidad" dataKey="fidelity" stroke="#3b82f6" fill="#3b82f6" fillOpacity={0.6} />
            <Radar name="Estabilidad" dataKey="stability" stroke="#10b981" fill="#10b981" fillOpacity={0.6} />
            <Radar name="Acuerdo de Signo" dataKey="signAgreement" stroke="#f59e0b" fill="#f59e0b" fillOpacity={0.6} />
            <Legend />
            <Tooltip />
          </RadarChart>
        </ResponsiveContainer>
        <div className="mt-4 grid grid-cols-3 gap-4 text-center">
          <div>
            <div className="text-sm text-gray-600">LIME vs SHAP</div>
            <div className="text-xl font-bold text-blue-600">{(featureAgreement.limeShap * 100).toFixed(0)}%</div>
          </div>
          <div>
            <div className="text-sm text-gray-600">SHAP vs TabNet</div>
            <div className="text-xl font-bold text-green-600">{(featureAgreement.shapTabnet * 100).toFixed(0)}%</div>
          </div>
          <div>
            <div className="text-sm text-gray-600">LIME vs TabNet</div>
            <div className="text-xl font-bold text-orange-600">{(featureAgreement.limeTabnet * 100).toFixed(0)}%</div>
          </div>
        </div>
      </div>
    </div>
  );

  // ============================================================================
  // VISTA LOCAL
  // ============================================================================

  const LocalView = () => {
    const shapData = shapValues || [];
    const sortedShap = [...shapData].sort((a, b) => Math.abs(b.shap) - Math.abs(a.shap));

    return (
      <div className="space-y-6">
        <div className="bg-white rounded-lg shadow-md p-6">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-lg font-semibold flex items-center gap-2">
              <Eye size={20} />
              Selección de Paciente
            </h3>
            <select
              value={selectedPatient}
              onChange={(e) => setSelectedPatient(e.target.value)}
              className="px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent"
            >
              <option value="P-4001">Paciente P-4001 (Alto Riesgo)</option>
              <option value="P-4002">Paciente P-4002 (Bajo Riesgo)</option>
            </select>
          </div>

          <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-6">
            <div className="text-center p-4 bg-blue-50 rounded-lg">
              <div className="text-sm text-gray-600">Predicción</div>
              <div className="text-2xl font-bold text-blue-600">
                {selectedPatient === 'P-4001' ? '85%' : '42%'}
              </div>
              <div className="text-xs text-gray-500">Riesgo Mortalidad</div>
            </div>
            <div className="text-center p-4 bg-green-50 rounded-lg">
              <div className="text-sm text-gray-600">Edad</div>
              <div className="text-2xl font-bold text-green-600">
                {selectedPatient === 'P-4001' ? '72' : '45'}
              </div>
              <div className="text-xs text-gray-500">años</div>
            </div>
            <div className="text-center p-4 bg-purple-50 rounded-lg">
              <div className="text-sm text-gray-600">Nivel O₂</div>
              <div className="text-2xl font-bold text-purple-600">
                {selectedPatient === 'P-4001' ? '88%' : '97%'}
              </div>
              <div className="text-xs text-gray-500">Saturación</div>
            </div>
            <div className="text-center p-4 bg-orange-50 rounded-lg">
              <div className="text-sm text-gray-600">PA Sistólica</div>
              <div className="text-2xl font-bold text-orange-600">
                {selectedPatient === 'P-4001' ? '165' : '125'}
              </div>
              <div className="text-xs text-gray-500">mmHg</div>
            </div>
          </div>
        </div>

        <div className="bg-white rounded-lg shadow-md p-6">
          <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
            <Target size={20} />
            Valores SHAP - Descomposición de la Predicción
          </h3>
          <ResponsiveContainer width="100%" height={400}>
            <BarChart data={sortedShap} layout="vertical">
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis type="number" domain={[-0.15, 0.35]} />
              <YAxis dataKey="feature" type="category" width={150} />
              <Tooltip />
              <Legend />
              <Bar dataKey="shap" name="SHAP" fill="#3b82f6">
                {sortedShap.map((entry, index) => (
                  <Cell key={`cell-${index}`} fill={entry.shap > 0 ? '#ef4444' : '#10b981'} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
          <div className="mt-4 p-4 bg-gray-50 rounded-lg">
            <p className="text-sm text-gray-700">
              <strong>Interpretación:</strong> Los valores positivos (rojo) aumentan el riesgo de mortalidad, 
              mientras que los negativos (verde) lo disminuyen. Las características más importantes están en la parte superior.
            </p>
          </div>
        </div>

        <div className="bg-white rounded-lg shadow-md p-6">
          <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
            <Activity size={20} />
            Comparación de Métodos XAI
          </h3>
          <ResponsiveContainer width="100%" height={350}>
            <BarChart data={shapData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="feature" angle={-45} textAnchor="end" height={100} />
              <YAxis />
              <Tooltip />
              <Legend />
              <Bar dataKey="shap" fill="#3b82f6" name="SHAP" />
              <Bar dataKey="lime" fill="#10b981" name="LIME" />
              <Bar dataKey="tabnet" fill="#f59e0b" name="TabNet Masks" />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="bg-white rounded-lg shadow-md p-6">
          <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
            <RefreshCw size={20} />
            Análisis What-If Interactivo
          </h3>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="space-y-4">
              {Object.entries(whatIfValues).map(([key, value]) => (
                <div key={key}>
                  <label className="block text-sm font-medium text-gray-700 mb-1 capitalize">
                    {key.replace(/([A-Z])/g, ' $1').trim()}
                  </label>
                  <input
                    type="range"
                    min={key === 'age' ? 18 : key === 'oxygenLevel' ? 70 : key === 'bloodPressure' ? 90 : key === 'heartRate' ? 40 : 0.5}
                    max={key === 'age' ? 100 : key === 'oxygenLevel' ? 100 : key === 'bloodPressure' ? 200 : key === 'heartRate' ? 150 : 5}
                    step={key === 'labValue' ? 0.1 : 1}
                    value={value}
                    onChange={(e) => setWhatIfValues({...whatIfValues, [key]: parseFloat(e.target.value)})}
                    className="w-full"
                  />
                  <div className="flex justify-between text-xs text-gray-500 mt-1">
                    <span>{key === 'age' ? 18 : key === 'oxygenLevel' ? 70 : key === 'bloodPressure' ? 90 : key === 'heartRate' ? 40 : 0.5}</span>
                    <span className="font-semibold text-blue-600">{value}</span>
                    <span>{key === 'age' ? 100 : key === 'oxygenLevel' ? 100 : key === 'bloodPressure' ? 200 : key === 'heartRate' ? 150 : 5}</span>
                  </div>
                </div>
              ))}
            </div>
            <div className="flex flex-col justify-center items-center bg-gradient-to-br from-blue-50 to-purple-50 rounded-lg p-8">
              <div className="text-sm text-gray-600 mb-2">Riesgo de Mortalidad Predicho</div>
              <div className="text-6xl font-bold mb-4" style={{
                color: calculateWhatIfPrediction > 0.7 ? '#ef4444' : calculateWhatIfPrediction > 0.4 ? '#f59e0b' : '#10b981'
              }}>
                {(calculateWhatIfPrediction * 100).toFixed(1)}%
              </div>
              <div className="w-full bg-gray-200 rounded-full h-4 mb-2">
                <div
                  className="h-4 rounded-full transition-all duration-300"
                  style={{
                    width: `${calculateWhatIfPrediction * 100}%`,
                    backgroundColor: calculateWhatIfPrediction > 0.7 ? '#ef4444' : calculateWhatIfPrediction > 0.4 ? '#f59e0b' : '#10b981'
                  }}
                />
              </div>
              <div className="text-xs text-gray-500 text-center mt-2">
                {calculateWhatIfPrediction > 0.7 ? 'Riesgo Alto' : calculateWhatIfPrediction > 0.4 ? 'Riesgo Moderado' : 'Riesgo Bajo'}
              </div>
            </div>
          </div>
        </div>
      </div>
    );
  };

  // ============================================================================
  // VISTA CONTRAFACTUAL
  // ============================================================================

  const CounterfactualView = () => {
    const cfData = counterfactuals || [];

    return (
      <div className="space-y-6">
        <div className="bg-gradient-to-r from-blue-600 to-purple-600 rounded-lg shadow-lg p-6 text-white">
          <h3 className="text-xl font-bold mb-2 flex items-center gap-2">
            <Target size={24} />
            Explicaciones Contrafactuales (DiCE)
          </h3>
          <p className="text-blue-100">
            Descubre las acciones mínimas necesarias para cambiar la predicción del paciente {selectedPatient} 
            de alto riesgo a bajo riesgo de mortalidad.
          </p>
        </div>

        {cfData.map((cf, index) => (
          <div key={cf.id} className="bg-white rounded-lg shadow-md p-6 border-l-4 border-blue-500">
            <div className="flex items-center justify-between mb-4">
              <h4 className="text-lg font-semibold">Escenario Contrafactual #{cf.id}</h4>
              <div className="flex gap-4">
                <div className="text-center">
                  <div className="text-sm text-gray-600">Riesgo Nuevo</div>
                  <div className="text-xl font-bold text-green-600">{(cf.predictedRisk * 100).toFixed(1)}%</div>
                </div>
                <div className="text-center">
                  <div className="text-sm text-gray-600">Costo Recurso</div>
                  <div className="text-xl font-bold text-blue-600">{cf.recourse.toFixed(1)}</div>
                </div>
                <div className="text-center">
                  <div className="text-sm text-gray-600">Factibilidad</div>
                  <div className="text-xl font-bold text-purple-600">{cf.feasibility.toFixed(1)}/6</div>
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <div>
                <h5 className="font-semibold mb-3 text-gray-700">Cambios Requeridos</h5>
                <div className="space-y-2">
                  {cf.changes.map((change, idx) => (
                    <div key={idx} className="flex items-center justify-between p-3 bg-gray-50 rounded-lg">
                      <div className="flex-1">
                        <div className="font-medium text-gray-800">{change.feature}</div>
                        <div className="text-sm text-gray-600">
                          {change.from} → {change.to} ({change.delta > 0 ? '+' : ''}{change.delta})
                        </div>
                      </div>
                      <div className={`text-xl font-bold ${change.delta > 0 ? 'text-green-600' : 'text-red-600'}`}>
                        {change.delta > 0 ? '↑' : '↓'}
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div>
                <h5 className="font-semibold mb-3 text-gray-700">Importancia Contrafactual (CFI)</h5>
                <ResponsiveContainer width="100%" height={200}>
                  <BarChart data={cf.cfi}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="feature" angle={-20} textAnchor="end" height={80} />
                    <YAxis domain={[0, 1]} />
                    <Tooltip />
                    <Bar dataKey="importance" fill="#8b5cf6" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        ))}

        <div className="bg-white rounded-lg shadow-md p-6">
          <h3 className="text-lg font-semibold mb-4">Comparación de Escenarios</h3>
          <ResponsiveContainer width="100%" height={300}>
            <ScatterChart>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="recourse" name="Costo de Recurso" label={{ value: 'Costo de Recurso', position: 'insideBottom', offset: -5 }} />
              <YAxis dataKey="feasibility" name="Factibilidad" label={{ value: 'Factibilidad', angle: -90, position: 'insideLeft' }} />
              <Tooltip cursor={{ strokeDasharray: '3 3' }} />
              <Scatter name="Escenarios" data={cfData} fill="#3b82f6">
                {cfData.map((entry, index) => (
                  <Cell key={`cell-${index}`} fill={entry.feasibility > 4.5 ? '#10b981' : entry.feasibility > 3.5 ? '#f59e0b' : '#ef4444'} />
                ))}
              </Scatter>
            </ScatterChart>
          </ResponsiveContainer>
          <p className="text-sm text-gray-600 mt-4 text-center">
            Los escenarios en verde son más factibles y requieren menor esfuerzo (óptimos)
          </p>
        </div>
      </div>
    );
  };

  // ============================================================================
  // VISTA DE FAIRNESS
  // ============================================================================

  const FairnessView = () => {
    const fairness = fairnessMetrics || {};

    return (
      <div className="space-y-6">
        <div className="bg-gradient-to-r from-red-600 to-orange-600 rounded-lg shadow-lg p-6 text-white">
          <h3 className="text-xl font-bold mb-2 flex items-center gap-2">
            <Shield size={24} />
            Auditoría de Sesgos Algorítmicos
          </h3>
          <p className="text-red-100">
            Análisis multidimensional de equidad algorítmica según atributos protegidos (Raza)
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div className="bg-white rounded-lg shadow-md p-6 border-t-4 border-red-500">
            <h4 className="font-semibold text-gray-700 mb-3">Paridad Demográfica</h4>
            <div className="text-3xl font-bold text-red-600 mb-2">
              {fairness.demographicParity?.difference.toFixed(2)}
            </div>
            <div className="text-sm text-gray-600 mb-2">Diferencia Absoluta</div>
            <div className="flex justify-between text-xs">
              <span>Ref: {(fairness.demographicParity?.reference * 100).toFixed(0)}%</span>
              <span>Prot: {(fairness.demographicParity?.protected * 100).toFixed(0)}%</span>
            </div>
            <div className="mt-3 px-2 py-1 bg-red-100 text-red-800 text-xs rounded text-center font-semibold">
              {fairness.demographicParity?.status}
            </div>
          </div>

          <div className="bg-white rounded-lg shadow-md p-6 border-t-4 border-orange-500">
            <h4 className="font-semibold text-gray-700 mb-3">Igualdad de Oportunidad</h4>
            <div className="text-3xl font-bold text-orange-600 mb-2">
              {fairness.equalOpportunity?.difference.toFixed(2)}
            </div>
            <div className="text-sm text-gray-600 mb-2">Diferencia TPR</div>
            <div className="flex justify-between text-xs">
              <span>Ref: {(fairness.equalOpportunity?.reference * 100).toFixed(0)}%</span>
              <span>Prot: {(fairness.equalOpportunity?.protected * 100).toFixed(0)}%</span>
            </div>
            <div className="mt-3 px-2 py-1 bg-orange-100 text-orange-800 text-xs rounded text-center font-semibold">
              {fairness.equalOpportunity?.status}
            </div>
          </div>

          <div className="bg-white rounded-lg shadow-md p-6 border-t-4 border-yellow-500">
            <h4 className="font-semibold text-gray-700 mb-3">Igualdad de Probabilidades</h4>
            <div className="text-sm text-gray-600 mb-1">TPR Diff</div>
            <div className="text-xl font-bold text-yellow-600 mb-1">
              {(fairness.equalizedOdds?.tprProtected - fairness.equalizedOdds?.tprReference).toFixed(2)}
            </div>
            <div className="text-sm text-gray-600 mb-1">FPR Diff</div>
            <div className="text-xl font-bold text-yellow-600 mb-2">
              {(fairness.equalizedOdds?.fprProtected - fairness.equalizedOdds?.fprReference).toFixed(2)}
            </div>
            <div className="mt-3 px-2 py-1 bg-yellow-100 text-yellow-800 text-xs rounded text-center font-semibold">
              {fairness.equalizedOdds?.status}
            </div>
          </div>
        </div>

        <div className="bg-white rounded-lg shadow-md p-6">
          <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
            <Users size={20} />
            Fairness de Subgrupos (Interseccionalidad)
          </h3>
          <ResponsiveContainer width="100%" height={350}>
            <BarChart data={fairness.subgroupFairness || []}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="group" angle={-45} textAnchor="end" height={100} />
              <YAxis domain={[0, 1]} />
              <Tooltip />
              <Legend />
              <Bar dataKey="dp" fill="#ef4444" name="Paridad Demográfica" />
              <Bar dataKey="eop" fill="#f59e0b" name="Igualdad de Oportunidad" />
              <Bar dataKey="eo" fill="#10b981" name="Equal. Odds (TPR)" />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="bg-white rounded-lg shadow-md p-6">
          <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
            <AlertCircle size={20} />
            Descomposición del Sesgo por Característica (SHAP)
          </h3>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={biasDecomposition} layout="vertical">
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis type="number" domain={[0, 0.4]} />
              <YAxis dataKey="feature" type="category" width={150} />
              <Tooltip />
              <Bar dataKey="contribution" fill="#ef4444">
                {biasDecomposition.map((entry, index) => (
                  <Cell key={`cell-${index}`} fill={entry.type === 'Proxy' ? '#ef4444' : '#3b82f6'} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
          <div className="mt-4 grid grid-cols-2 gap-4">
            <div className="p-4 bg-red-50 rounded-lg">
              <div className="flex items-center gap-2 text-red-700 font-semibold mb-2">
                <AlertCircle size={16} />
                Características Proxy Detectadas
              </div>
              <ul className="text-sm text-gray-700 space-y-1">
                {biasDecomposition.filter(f => f.type === 'Proxy').map((f, i) => (
                  <li key={i}>• {f.feature} ({(f.contribution * 100).toFixed(1)}%)</li>
                ))}
              </ul>
            </div>
            <div className="p-4 bg-blue-50 rounded-lg">
              <div className="flex items-center gap-2 text-blue-700 font-semibold mb-2">
                <Info size={16} />
                Características Legítimas
              </div>
              <ul className="text-sm text-gray-700 space-y-1">
                {biasDecomposition.filter(f => f.type === 'Legítima').map((f, i) => (
                  <li key={i}>• {f.feature} ({(f.contribution * 100).toFixed(1)}%)</li>
                ))}
              </ul>
            </div>
          </div>
        </div>

        <div className="bg-white rounded-lg shadow-md p-6">
          <h3 className="text-lg font-semibold mb-4">Recomendaciones de Mitigación</h3>
          <div className="space-y-3">
            <div className="p-4 bg-blue-50 border-l-4 border-blue-500 rounded">
              <div className="font-semibold text-blue-900 mb-1">1. Eliminación de Características Proxy</div>
              <p className="text-sm text-gray-700">
                Remover o reducir el peso de las variables altamente correlacionadas con el atributo protegido 
                (Código Postal, Tipo de Seguro) que no aportan valor predictivo legítimo.
              </p>
            </div>
            <div className="p-4 bg-green-50 border-l-4 border-green-500 rounded">
              <div className="font-semibold text-green-900 mb-1">2. Re-balanceo y Re-entrenamiento</div>
              <p className="text-sm text-gray-700">
                Aplicar técnicas de re-sampling (SMOTE) o re-weighting en los grupos subrepresentados 
                para equilibrar las tasas de error entre subgrupos.
              </p>
            </div>
            <div className="p-4 bg-purple-50 border-l-4 border-purple-500 rounded">
              <div className="font-semibold text-purple-900 mb-1">3. Constraints de Fairness en Entrenamiento</div>
              <p className="text-sm text-gray-700">
                Incorporar penalizaciones de equidad durante el entrenamiento usando frameworks como 
                Fairlearn o AIF360 para garantizar Igualdad de Oportunidad.
              </p>
            </div>
          </div>
        </div>
      </div>
    );
  };

  // ============================================================================
  // RENDER PRINCIPAL
  // ============================================================================

  return (
    <div className="min-h-screen bg-gray-50 p-6">
      <div className="max-w-7xl mx-auto">
        <header className="mb-8">
          <div className="bg-gradient-to-r from-blue-600 via-purple-600 to-pink-600 rounded-lg shadow-xl p-8 text-white">
            <h1 className="text-4xl font-bold mb-3">
              Sistema Avanzado de XAI y Auditoría de Modelos Caja Negra
            </h1>
            <p className="text-blue-100 text-lg mb-4">
              Predicción de Mortalidad Hospitalaria en UCI con MIMIC-IV Dataset
            </p>
            <div className="flex items-center gap-6 text-sm">
              <div className="flex items-center gap-2">
                <Brain size={18} />
                <span>TabNet Deep Learning</span>
              </div>
              <div className="flex items-center gap-2">
                <Zap size={18} />
                <span>SHAP + LIME + DiCE</span>
              </div>
              <div className="flex items-center gap-2">
                <Shield size={18} />
                <span>Auditoría de Fairness</span>
              </div>
              <div className="flex items-center gap-2">
                <Activity size={18} />
                <span>AUC: 0.89</span>
              </div>
            </div>
          </div>
        </header>

        <nav className="mb-6 flex flex-wrap gap-3">
          <TabButton id="overview" label="Vista Global" icon={TrendingUp} />
          <TabButton id="local" label="Explicación Local" icon={Eye} />
          <TabButton id="counterfactual" label="Contrafactuales" icon={Target} />
          <TabButton id="fairness" label="Auditoría Fairness" icon={Shield} />
        </nav>

        <main>
          {selectedTab === 'overview' && <OverviewView />}
          {selectedTab === 'local' && <LocalView />}
          {selectedTab === 'counterfactual' && <CounterfactualView />}
          {selectedTab === 'fairness' && <FairnessView />}
        </main>

        <footer className="mt-12 text-center text-gray-600 text-sm border-t pt-6">
          <p className="mb-2">
            <strong>Sistema de IA Confiable (TAI)</strong> - Proyecto Avanzado de Ciencia de Datos
          </p>
          <p>
            Implementación de Explicabilidad (LIME/SHAP), Contrafactuales (DiCE) y Auditoría de Sesgos 
            para Modelos de Aprendizaje Profundo en Entornos Críticos de Salud
          </p>
          <div className="mt-4 flex justify-center gap-4 text-xs">
            <span className="flex items-center gap-1">
              <Download size={14} />
              Exportar Reporte
            </span>
            <span className="flex items-center gap-1">
              <Filter size={14} />
              Filtros Avanzados
            </span>
            <span className="flex items-center gap-1">
              <Info size={14} />
              Documentación
            </span>
          </div>
        </footer>
      </div>
    </div>
  );
};

export default XAIAuditDashboard;