import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import statsmodels.api as sm  # ✅ Import necessário para regressão linear

# ----------------------------
# Exercício A
# ----------------------------

# Montar a base de dados
dados = pd.DataFrame({
    'Qtd_Poluente': [1, 2, 3, 4, 5, 6],
    'Dano_Eco': [3, 6, 7, 10, 10, 12]
})

# Gráfico de Dispersão
sns.scatterplot(x='Qtd_Poluente', y='Dano_Eco', data=dados)
plt.title('Dispersão: Quantidade de Poluente x Dano Ecológico')
plt.xlabel('Quantidade de Poluentes (µg/L)')
plt.ylabel('Dano Ecológico')
plt.show()

# Covariância
print("Matriz de Covariância:")
print(np.cov(dados['Qtd_Poluente'], dados['Dano_Eco']))

# Correlação de Pearson
print("\nMatriz de Correlação de Pearson:")
print(np.corrcoef(dados['Qtd_Poluente'], dados['Dano_Eco']))

# Gráfico de Correlação (Heatmap)
sns.heatmap(dados.corr(), annot=True, cmap='coolwarm')
plt.title('Matriz de Correlação')
plt.show()

# ----------------------------
# Exercício B
# ----------------------------

# Regressão Linear com Statsmodels
X = sm.add_constant(dados['Qtd_Poluente'])  # Adiciona constante para o intercepto
modelo = sm.OLS(dados['Dano_Eco'], X).fit()  # Ajusta o modelo

print("\nResumo da Regressão Linear:")
print(modelo.summary())

# Gráfico de Dispersão com Linha de Regressão
sns.regplot(x='Qtd_Poluente', y='Dano_Eco', data=dados, line_kws={"color": "red"})
plt.title('Dispersão com Linha de Regressão Linear')
plt.xlabel('Quantidade de Poluentes (µg/L)')
plt.ylabel('Dano Ecológico')
plt.show()

# C
print(modelo.summary())

# D
# Adj. R-squared:                  0.940
# F-statistic:                     80.00

#E
nova_obs = 9
intercepto, coeficiente = modelo.params
print(intercepto + coeficiente * nova_obs)  # Previsão para 9 µg/L

# F
# Se a quantidade de poluente for 9Ug/L, espera-se que o dano ecologico seja classificado entre 17 e 18