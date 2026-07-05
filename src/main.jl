# ----------------------------------------------------------------------------------------------
# ----------------------------------------------------------------------------------------------


#Grupo 13 (XOVES) B

# ----------------------------------------------------------------------------------------------
# Script de Prueba de las funcines realizadas en la practica 2
#
# Este es un codigo meramente de ejecucion y prueba, la interpretacion de los resultados, graficas y conclusiones
# iran en la memoria. Ademas, el bucle de busqueda se encuentra metido en docstrings para evitar una ejecucion involuntaria
# Tambien, para cada uno de los resultados que se muestran en la memoria se ha ido cambiando la parte necesaria
# de este codigo, por lo que no mostramos todas las lineas de ejecucion de todos los modelos (repeticion constante), 
# sino solo una que fuimos modificando a medida que avanzabamos y guardabamos resultados.
# ----------------------------------------------------------------------------------------------


include("models.jl")
include("utils.jl")


datos = readdlm("data/dataset.txt", ';', '\n');
inputs = convert(Array{Float32,2}, (datos[:,1:11]));
targets = convert(Array, datos[:,12]);
classes = unique(targets);

targetsHot = oneHotEncoding(targets, classes);
seed!(1)
numFolds = 10;

# Parametros principales de la RNA y del proceso de entrenamiento
topology = [2, 1]; # Dos capas ocultas con 4 neuronas la primera y 3 la segunda
learningRate = 0.01; # Tasa de aprendizaje
numMaxEpochs = 1000; # Numero maximo de ciclos de entrenamiento
validationRatio = 0.0; # Porcentaje de patrones que se usaran para validacion. Puede ser 0, para no usar validacion
maxEpochsVal = 6; # Numero de ciclos en los que si no se mejora el loss en el conjunto de validacion, se para el entrenamiento
numRepetitionsANNTraining = 50; # Numero de veces que se va a entrenar la RNA para cada fold por el hecho de ser no determinístico el entrenamiento

# Parametros del SVM
kernel = "rbf";
kernelDegree = 3;
kernelGamma = 2;
C=1;

# Parametros del arbol de decision
maxDepth = 4;

# Parapetros de kNN
numNeighbors = 9;


# Creamos los indices de validacion cruzada
crossValidationIndices = crossvalidation(targets, numFolds);

# Normalizamos las entradas, a pesar de que algunas se vayan a utilizar para test
normalizeMinMax!(inputs); #hay que recordar normalizar cuando sea necesario
tar = convert(Vector{Any}, targets); #Para evitar ambiguedades, se convierte targets a Vector{Any}
@assert tar == targets;


#Cargamos el modelo final

using Serialization
filename = "models/modelo_final.jls"

#open(filename, "w") do f
#    serialize(f, modelo_elegido)
#end

loaded_model = open(filename) do f
    deserialize(f)
end




#fit!(loaded_model, inputs, targetsHot) #Se reentrena el modelo cargado en caso de ser necesario




# Entrenamos las RR.NN.AA.
modelHyperparameters = Dict();
modelHyperparameters["topology"] = topology;
modelHyperparameters["learningRate"] = learningRate;
modelHyperparameters["validationRatio"] = validationRatio;
modelHyperparameters["numExecutions"] = numRepetitionsANNTraining;
modelHyperparameters["maxEpochs"] = numMaxEpochs;
modelHyperparameters["maxEpochsVal"] = maxEpochsVal;
#(no es necesario meter los datos transpuestos, se hace dentro de la funcion)
ann = modelCrossValidation(:ANN, modelHyperparameters, inputs, tar, crossValidationIndices);



# Entrenamos las SVM
modelHyperparameters = Dict();
modelHyperparameters["kernel"] = kernel;
modelHyperparameters["kernelDegree"] = kernelDegree;
modelHyperparameters["kernelGamma"] = kernelGamma;
modelHyperparameters["C"] = C;
svm = modelCrossValidation(:SVM, modelHyperparameters, inputs, tar, crossValidationIndices);


# Entrenamos los arboles de decision
dt = modelCrossValidation(:DecisionTree, Dict("maxDepth" => maxDepth), inputs, tar, crossValidationIndices);

# Entrenamos los kNN
knn = modelCrossValidation(:kNN, Dict("numNeighbors" => numNeighbors), inputs, tar, crossValidationIndices);


#Para sacar estadisticas y matrices de confusion (habria que ir cambiando de modelo para cada conjunto de metricas diferente)
#outputs = predict(loaded_model, inputs) #Para SVM, DT y kNN
#outputs = ann(inputs')' # Para RNA

#printConfusionMatrix(oneHotEncoding(outputs), oneHotEncoding(targets), weighted=true)


#Se usa oneHotEncoding por que como estamos trabajando en un problema binario sabemols que siempre va a ser 0 o 1


# Primera ventana de búsqueda
windowWidth = 150
windowHeight = 50

#Segunda ventana de búsqueda
windowWidth3 = 120
windowHeight3 = 40

windowLocations = Array{Int64,1}[]; #Se guarda donde SI hay matricula
processedPositions = []

"""
Para no ejecutar el bucle de búsqueda (dura demasiado) sin querer, usamos docstring, pero se puede comprobar que todo funciona quitandolos, o yendo 
paso a paso.

# Bucle de busqueda, como son solo tres imagens de test simplemente hay quhe cambiar el [1] por [2] o [3] segun la prueba correspondiente
for x1 = 1:size(colorTestDataset[1],2)-windowWidth
    for y1 = 1:size(colorTestDataset[1],1)-windowHeight
        x2 = x1 + windowWidth
        y2 = y1 + windowHeight

                # Verificar si la posición ya ha sido procesada
        if [x1, x2, y1, y2] in processedPositions
            continue
        end

        if all(detectar_matricula(colorTestDataset[1][y1:y2, x1:x2, :], grayTestDataset[1][y1:y2, x1:x2], loaded_model)) == true
            push!(windowLocations, [x1, x2, y1, y2])
        end
        push!(processedPositions, [x1, x2, y1, y2])
    end
end

processedPositions
windowl = windowLocations

#Aplicamos las ventanas de deteccion a la imagen
for i in 1:size(windowl,1)
    setRedBox!(colorTestDataset[1], windowl[i][1], windowl[i][2], windowl[i][3], windowl[i][4]);
end

# # Mostramos la imagen
display(colorTestDataset[1]);



"""
