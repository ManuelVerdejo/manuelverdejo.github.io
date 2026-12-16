/**
 * js/data/certificates.js
 * Centralized catalog of all 63 verified certificates across 7 tracks (ES & EN),
 * with top 8 flagship credentials marked as featured.
 */
(function () {
    'use strict';

    window.PORTFOLIO_CERTIFICATES = {
        es: [
            {
                id: 'analytics-productivity',
                title: 'Herramientas de Análisis y Productividad',
                items: [
                    { title: 'Análisis de Datos – Coursera + Google (240 H)', url: 'certificates/analytics-productivity/google-data-analytics-professional.pdf', featured: true, issuer: 'Google · Coursera (240h)' },
                    { title: 'Data Analytics with Excel', url: 'certificates/analytics-productivity/data-analytics-with-excel.pdf' },
                    { title: 'Excel Regression Analysis', url: 'certificates/analytics-productivity/excel-regression-analysis.pdf' },
                    { title: 'Exploratory Data Analysis Essentials', url: 'certificates/analytics-productivity/exploratory-data-analysis-essentials.pdf' },
                    { title: 'Financial Risk Analytics', url: 'certificates/analytics-productivity/financial-risk-analytics.pdf' },
                    { title: 'Análisis y Visualización de Datos con Excel y Power BI – BILIB (125 H)', url: 'certificates/analytics-productivity/bilib-analisis-visualizacion-excel-powerbi.pdf' },
                    { title: 'Microsoft Excel 2016 – BILIB (75 H)', url: 'certificates/analytics-productivity/bilib-microsoft-excel-2016.pdf' },
                    { title: 'Microsoft Access 2016 – BILIB (75 H)', url: 'certificates/analytics-productivity/bilib-microsoft-access-2016.pdf' },
                    { title: 'LibreOffice Calc 3 – BILIB (25 H)', url: 'certificates/analytics-productivity/bilib-libreoffice-calc-3.pdf' }
                ]
            },
            {
                id: 'business-intelligence',
                title: 'Business Intelligence y Power BI',
                items: [
                    { title: 'Power BI para Principiantes: Análisis de Datos (2019)', url: 'certificates/business-intelligence/powerbi-principiantes-analisis-datos-2019.pdf' },
                    { title: 'Power BI Esencial (2020)', url: 'certificates/business-intelligence/powerbi-esencial-2020.pdf' },
                    { title: 'Power BI – Modelado de Datos con DAX', url: 'certificates/business-intelligence/powerbi-modelado-datos-dax.pdf', featured: true, issuer: 'Power BI · DAX' },
                    { title: 'Data Visualization with Power BI', url: 'certificates/business-intelligence/data-visualization-with-powerbi.pdf' },
                    { title: 'Business Intelligence y Análisis de Big Data – BILIB (120 H)', url: 'certificates/business-intelligence/bilib-business-intelligence-big-data.pdf', featured: true, issuer: 'BILIB (120h)' }
                ]
            },
            {
                id: 'databases-sql',
                title: 'Gestión de Bases de Datos y SQL',
                items: [
                    { title: 'Advanced SQL', url: 'certificates/databases-sql/advanced-sql.pdf', featured: true, issuer: 'SQL Track' },
                    { title: 'Analytics with SQL and Python', url: 'certificates/databases-sql/analytics-with-sql-and-python.pdf' },
                    { title: 'SQL for Data Science', url: 'certificates/databases-sql/sql-for-data-science.pdf', featured: true, issuer: 'SQL Track' }
                ]
            },
            {
                id: 'python-ml-ai',
                title: 'Python, Machine Learning e Inteligencia Artificial',
                items: [
                    { title: 'Curso de Python', url: 'certificates/python-ml-ai/curso-python.pdf' },
                    { title: 'Python Data Wrangling', url: 'certificates/python-ml-ai/python-data-wrangling.pdf' },
                    { title: 'Python for Data Science', url: 'certificates/python-ml-ai/python-for-data-science.pdf' },
                    { title: 'Python for Machine Learning and Data Science', url: 'certificates/python-ml-ai/python-for-ml-and-ds.pdf', featured: true, issuer: 'Python & ML' },
                    { title: 'Introduction to Neural Network', url: 'certificates/python-ml-ai/introduction-to-neural-network.pdf' },
                    { title: 'Neural Network in R', url: 'certificates/python-ml-ai/neural-network-in-r.pdf' },
                    { title: 'KNN and Naive Bayes Algorithm', url: 'certificates/python-ml-ai/knn-and-naive-bayes-algorithm.pdf' },
                    { title: 'Batch Normalization', url: 'certificates/python-ml-ai/batch-normalization.pdf' },
                    { title: 'Introduction to Natural Language Processing (NLP)', url: 'certificates/python-ml-ai/introduction-to-nlp.pdf' },
                    { title: 'Artificial Intelligence Projects', url: 'certificates/python-ml-ai/artificial-intelligence-projects.pdf' },
                    { title: 'Big Data and AI', url: 'certificates/python-ml-ai/big-data-and-ai.pdf' },
                    { title: 'AI and Big Data in IoT', url: 'certificates/python-ml-ai/ai-and-big-data-in-iot.pdf' },
                    { title: 'Business Applications of Data Science, AI, and ML', url: 'certificates/python-ml-ai/business-applications-ds-ai-ml.pdf' },
                    { title: 'Dynamic Programming', url: 'certificates/python-ml-ai/dynamic-programming.pdf' },
                    { title: 'Linear Programming for Data Science', url: 'certificates/python-ml-ai/linear-programming-for-data-science.pdf' }
                ]
            },
            {
                id: 'statistics-r',
                title: 'Análisis Estadístico con R y Matemáticas',
                items: [
                    { title: 'R for Data Science', url: 'certificates/statistics-r/r-for-data-science.pdf' },
                    { title: 'Clustering in R', url: 'certificates/statistics-r/clustering-in-r.pdf' },
                    { title: 'Analysis of Variance (ANOVA)', url: 'certificates/statistics-r/analysis-of-variance.pdf' },
                    { title: 'Principal Component Analysis (PCA)', url: 'certificates/statistics-r/principal-component-analysis.pdf' },
                    { title: 'k-Fold Cross Validation', url: 'certificates/statistics-r/k-fold-cross-validation.pdf' },
                    { title: 'Multivariate Time Series Forecasting in R', url: 'certificates/statistics-r/multivariate-time-series-forecasting-in-r.pdf', featured: true, issuer: 'Statistics & R' },
                    { title: 'Predictive Modeling and Analytics – Regression', url: 'certificates/statistics-r/predictive-modeling-and-analytics-regression.pdf' },
                    { title: 'Statistical Methods for Decision Making', url: 'certificates/statistics-r/statistical-methods-for-decision-making.pdf' },
                    { title: 'Data Science Mathematics', url: 'certificates/statistics-r/data-science-mathematics.pdf' },
                    { title: 'Probability for Data Science', url: 'certificates/statistics-r/probability-for-data-science.pdf' }
                ]
            },
            {
                id: 'cloud-cybersecurity',
                title: 'Cloud Computing y Ciberseguridad',
                items: [
                    { title: 'Cloud Foundations', url: 'certificates/cloud-cybersecurity/cloud-foundations.pdf' },
                    { title: 'Microsoft Azure Application', url: 'certificates/cloud-cybersecurity/microsoft-azure-application.pdf', featured: true, issuer: 'Cloud · Azure' },
                    { title: 'Advanced Cyber Security – Threats and Governance', url: 'certificates/cloud-cybersecurity/advanced-cyber-security-threats-governance.pdf' },
                    { title: 'Ciberseguridad en el Teletrabajo', url: 'certificates/cloud-cybersecurity/ciberseguridad-en-el-teletrabajo.pdf' },
                    { title: 'Protección y Seguridad Informática en la Empresa – BILIB', url: 'certificates/cloud-cybersecurity/bilib-proteccion-seguridad-informatica-empresa.pdf' }
                ]
            },
            {
                id: 'complementary',
                title: 'Competencias Complementarias, Gestión y UX',
                items: [
                    { title: 'Data Science Foundations', url: 'certificates/complementary/data-science-foundations.pdf' },
                    { title: 'Data Science Projects', url: 'certificates/complementary/data-science-projects.pdf' },
                    { title: 'Popular Applications of Data Science', url: 'certificates/complementary/popular-applications-of-data-science.pdf' },
                    { title: 'Market Basket Analysis', url: 'certificates/complementary/market-basket-analysis.pdf' },
                    { title: 'Gestión de Proyectos – Coursera + Google (240 H)', url: 'certificates/complementary/google-project-management-professional.pdf' },
                    { title: 'Aspectos Básicos del Diseño de Experiencia de Usuario (UX) – Coursera + Google', url: 'certificates/complementary/google-ux-design-fundamentals.pdf' },
                    { title: 'Digitaliza Paso a Paso tu Negocio con Herramientas de Google', url: 'certificates/complementary/google-digitaliza-tu-negocio.pdf' },
                    { title: 'Iniciación al Uso de Herramientas de Google – BILIB (90 H)', url: 'certificates/complementary/bilib-iniciacion-herramientas-google.pdf' },
                    { title: 'Metodologías para la Gestión de Proyectos TIC – BILIB', url: 'certificates/complementary/bilib-metodologias-gestion-proyectos-tic.pdf' },
                    { title: 'Iniciación a HTML, CSS y JavaScript – BILIB', url: 'certificates/complementary/bilib-iniciacion-html-css-javascript.pdf' },
                    { title: 'Generador de Contenidos Digitales – BILIB', url: 'certificates/complementary/bilib-generador-contenidos-digitales.pdf' },
                    { title: 'Comercio Electrónico y Marketing Online – BILIB (90 H)', url: 'certificates/complementary/bilib-comercio-electronico-marketing-online.pdf' },
                    { title: 'Fundamentos del Marketing Digital', url: 'certificates/complementary/google-fundamentos-marketing-digital.pdf' },
                    { title: 'Marketing Online para Pymes – BILIB (115 H)', url: 'certificates/complementary/bilib-marketing-online-pymes.pdf' },
                    { title: 'Pensamiento Crítico en un Mundo Digital – BILIB (70 H)', url: 'certificates/complementary/bilib-pensamiento-critico-mundo-digital.pdf' },
                    { title: 'Productividad Personal – Google Activate (40 H)', url: 'certificates/complementary/google-productividad-personal.pdf' }
                ]
            }
        ],
        en: [
            {
                id: 'analytics-productivity',
                title: 'Analysis Tools & Productivity',
                items: [
                    { title: 'Google Data Analytics Professional – Coursera + Google (240 H)', url: 'certificates/analytics-productivity/google-data-analytics-professional.pdf', featured: true, issuer: 'Google · Coursera (240h)' },
                    { title: 'Data Analytics with Excel', url: 'certificates/analytics-productivity/data-analytics-with-excel.pdf' },
                    { title: 'Excel Regression Analysis', url: 'certificates/analytics-productivity/excel-regression-analysis.pdf' },
                    { title: 'Exploratory Data Analysis Essentials', url: 'certificates/analytics-productivity/exploratory-data-analysis-essentials.pdf' },
                    { title: 'Financial Risk Analytics', url: 'certificates/analytics-productivity/financial-risk-analytics.pdf' },
                    { title: 'Data Analysis & Visualization with Excel and Power BI – BILIB (125 H)', url: 'certificates/analytics-productivity/bilib-analisis-visualizacion-excel-powerbi.pdf' },
                    { title: 'Microsoft Excel 2016 – BILIB (75 H)', url: 'certificates/analytics-productivity/bilib-microsoft-excel-2016.pdf' },
                    { title: 'Microsoft Access 2016 – BILIB (75 H)', url: 'certificates/analytics-productivity/bilib-microsoft-access-2016.pdf' },
                    { title: 'LibreOffice Calc 3 – BILIB (25 H)', url: 'certificates/analytics-productivity/bilib-libreoffice-calc-3.pdf' }
                ]
            },
            {
                id: 'business-intelligence',
                title: 'Business Intelligence & Power BI',
                items: [
                    { title: 'Power BI for Beginners: Data Analysis (2019)', url: 'certificates/business-intelligence/powerbi-principiantes-analisis-datos-2019.pdf' },
                    { title: 'Power BI Essential (2020)', url: 'certificates/business-intelligence/powerbi-esencial-2020.pdf' },
                    { title: 'Power BI – Data Modeling with DAX', url: 'certificates/business-intelligence/powerbi-modelado-datos-dax.pdf', featured: true, issuer: 'Power BI · DAX' },
                    { title: 'Data Visualization with Power BI', url: 'certificates/business-intelligence/data-visualization-with-powerbi.pdf' },
                    { title: 'Business Intelligence & Big Data Analysis – BILIB (120 H)', url: 'certificates/business-intelligence/bilib-business-intelligence-big-data.pdf', featured: true, issuer: 'BILIB (120h)' }
                ]
            },
            {
                id: 'databases-sql',
                title: 'Database Management & SQL',
                items: [
                    { title: 'Advanced SQL', url: 'certificates/databases-sql/advanced-sql.pdf', featured: true, issuer: 'SQL Track' },
                    { title: 'Analytics with SQL and Python', url: 'certificates/databases-sql/analytics-with-sql-and-python.pdf' },
                    { title: 'SQL for Data Science', url: 'certificates/databases-sql/sql-for-data-science.pdf', featured: true, issuer: 'SQL Track' }
                ]
            },
            {
                id: 'python-ml-ai',
                title: 'Python, Machine Learning & Artificial Intelligence',
                items: [
                    { title: 'Python Programming Course', url: 'certificates/python-ml-ai/curso-python.pdf' },
                    { title: 'Python Data Wrangling', url: 'certificates/python-ml-ai/python-data-wrangling.pdf' },
                    { title: 'Python for Data Science', url: 'certificates/python-ml-ai/python-for-data-science.pdf' },
                    { title: 'Python for Machine Learning and Data Science', url: 'certificates/python-ml-ai/python-for-ml-and-ds.pdf', featured: true, issuer: 'Python & ML' },
                    { title: 'Introduction to Neural Network', url: 'certificates/python-ml-ai/introduction-to-neural-network.pdf' },
                    { title: 'Neural Network in R', url: 'certificates/python-ml-ai/neural-network-in-r.pdf' },
                    { title: 'KNN and Naive Bayes Algorithm', url: 'certificates/python-ml-ai/knn-and-naive-bayes-algorithm.pdf' },
                    { title: 'Batch Normalization', url: 'certificates/python-ml-ai/batch-normalization.pdf' },
                    { title: 'Introduction to Natural Language Processing (NLP)', url: 'certificates/python-ml-ai/introduction-to-nlp.pdf' },
                    { title: 'Artificial Intelligence Projects', url: 'certificates/python-ml-ai/artificial-intelligence-projects.pdf' },
                    { title: 'Big Data and AI', url: 'certificates/python-ml-ai/big-data-and-ai.pdf' },
                    { title: 'AI and Big Data in IoT', url: 'certificates/python-ml-ai/ai-and-big-data-in-iot.pdf' },
                    { title: 'Business Applications of Data Science, AI, and ML', url: 'certificates/python-ml-ai/business-applications-ds-ai-ml.pdf' },
                    { title: 'Dynamic Programming', url: 'certificates/python-ml-ai/dynamic-programming.pdf' },
                    { title: 'Linear Programming for Data Science', url: 'certificates/python-ml-ai/linear-programming-for-data-science.pdf' }
                ]
            },
            {
                id: 'statistics-r',
                title: 'Statistical Analysis with R & Mathematics',
                items: [
                    { title: 'R for Data Science', url: 'certificates/statistics-r/r-for-data-science.pdf' },
                    { title: 'Clustering in R', url: 'certificates/statistics-r/clustering-in-r.pdf' },
                    { title: 'Analysis of Variance (ANOVA)', url: 'certificates/statistics-r/analysis-of-variance.pdf' },
                    { title: 'Principal Component Analysis (PCA)', url: 'certificates/statistics-r/principal-component-analysis.pdf' },
                    { title: 'k-Fold Cross Validation', url: 'certificates/statistics-r/k-fold-cross-validation.pdf' },
                    { title: 'Multivariate Time Series Forecasting in R', url: 'certificates/statistics-r/multivariate-time-series-forecasting-in-r.pdf', featured: true, issuer: 'Statistics & R' },
                    { title: 'Predictive Modeling and Analytics – Regression', url: 'certificates/statistics-r/predictive-modeling-and-analytics-regression.pdf' },
                    { title: 'Statistical Methods for Decision Making', url: 'certificates/statistics-r/statistical-methods-for-decision-making.pdf' },
                    { title: 'Data Science Mathematics', url: 'certificates/statistics-r/data-science-mathematics.pdf' },
                    { title: 'Probability for Data Science', url: 'certificates/statistics-r/probability-for-data-science.pdf' }
                ]
            },
            {
                id: 'cloud-cybersecurity',
                title: 'Cloud Computing & Cybersecurity',
                items: [
                    { title: 'Cloud Foundations', url: 'certificates/cloud-cybersecurity/cloud-foundations.pdf' },
                    { title: 'Microsoft Azure Application', url: 'certificates/cloud-cybersecurity/microsoft-azure-application.pdf', featured: true, issuer: 'Cloud · Azure' },
                    { title: 'Advanced Cyber Security – Threats and Governance', url: 'certificates/cloud-cybersecurity/advanced-cyber-security-threats-governance.pdf' },
                    { title: 'Cybersecurity in Remote Work', url: 'certificates/cloud-cybersecurity/ciberseguridad-en-el-teletrabajo.pdf' },
                    { title: 'Information Security & Enterprise Protection – BILIB', url: 'certificates/cloud-cybersecurity/bilib-proteccion-seguridad-informatica-empresa.pdf' }
                ]
            },
            {
                id: 'complementary',
                title: 'Complementary Competencies, Management & UX',
                items: [
                    { title: 'Data Science Foundations', url: 'certificates/complementary/data-science-foundations.pdf' },
                    { title: 'Data Science Projects', url: 'certificates/complementary/data-science-projects.pdf' },
                    { title: 'Popular Applications of Data Science', url: 'certificates/complementary/popular-applications-of-data-science.pdf' },
                    { title: 'Market Basket Analysis', url: 'certificates/complementary/market-basket-analysis.pdf' },
                    { title: 'Project Management – Coursera + Google (240 H)', url: 'certificates/complementary/google-project-management-professional.pdf' },
                    { title: 'UX Design Fundamentals – Coursera + Google', url: 'certificates/complementary/google-ux-design-fundamentals.pdf' },
                    { title: 'Digitalizing Your Business Step by Step with Google Tools', url: 'certificates/complementary/google-digitaliza-tu-negocio.pdf' },
                    { title: 'Introduction to Google Tools – BILIB (90 H)', url: 'certificates/complementary/bilib-iniciacion-herramientas-google.pdf' },
                    { title: 'ICT Project Management Methodologies – BILIB', url: 'certificates/complementary/bilib-metodologias-gestion-proyectos-tic.pdf' },
                    { title: 'Introduction to HTML, CSS & JavaScript – BILIB', url: 'certificates/complementary/bilib-iniciacion-html-css-javascript.pdf' },
                    { title: 'Digital Content Creator – BILIB', url: 'certificates/complementary/bilib-generador-contenidos-digitales.pdf' },
                    { title: 'E-commerce and Online Marketing – BILIB (90 H)', url: 'certificates/complementary/bilib-comercio-electronico-marketing-online.pdf' },
                    { title: 'Digital Marketing Fundamentals', url: 'certificates/complementary/google-fundamentos-marketing-digital.pdf' },
                    { title: 'Online Marketing for SMEs – BILIB (115 H)', url: 'certificates/complementary/bilib-marketing-online-pymes.pdf' },
                    { title: 'Critical Thinking in a Digital World – BILIB (70 H)', url: 'certificates/complementary/bilib-pensamiento-critico-mundo-digital.pdf' },
                    { title: 'Personal Productivity – Google Activate (40 H)', url: 'certificates/complementary/google-productividad-personal.pdf' }
                ]
            }
        ]
    };
})();
