# ----------------------------------------------------------------------------------------------
# ----------------------------------------------------------------------------------------------


#Grupo 13 (XOVES) B

# ----------------------------------------------------------------------------------------------
# Script de funciones usadas para el procesamiento de imagenes en la practica 2
#
# A lo ya dado, se le agregan las funciones de featureExtraction y detectar_matricula, ademas, al final
# del script hay, en docstrings, una serie de pruebas que realizamos de las funciones y metodos.
# ----------------------------------------------------------------------------------------------


using JLD2
using Images

# Functions that allow the conversion from images to Float64 arrays
imageToGrayArray(image:: Array{<:Colorant,2}) = convert(Array{Float64,2}, gray.(Gray.(image)));
function imageToColorArray(image::Array{<:Colorant,2})
    matrix = Array{Float64, 3}(undef, size(image,1), size(image,2), 3)
    image = RGB.(image);
    matrix[:,:,1] = convert(Array{Float64,2}, red.(image));
    matrix[:,:,2] = convert(Array{Float64,2}, green.(image));
    matrix[:,:,3] = convert(Array{Float64,2}, blue.(image));
    return matrix;
end;

# Some functions to display an image stored as Float64 matrix
# Overload the existing display function, either for graysacale or color images
import Base.display
display(image::Array{Float64,2}) = display(Gray.(image));
display(image::Array{Float64,3}) = (@assert(size(image,3)==3); display(RGB.(image[:,:,1], image[:,:,2], image[:,:,3])); )

# Function to read all of the images in a folder and return them as 2 Float64 arrays: one with color components (3D array) and the other with grayscale components (2D array)
function loadFolderImages(folderName::String)
    isImageExtension(fileName::String) = any(uppercase(fileName[end-3:end]) .== [".JPG", ".PNG", ".BMP"]);
    images = [];
    for fileName in readdir(folderName)
        if isImageExtension(fileName)
            image = load(string(folderName, "/", fileName));
            # Check that they are color images
            # @assert(isa(image, Array{RGBA{Normed{UInt8,8}},2}) || isa(image, Array{RGB{Normed{UInt8,8}},2}))
            @assert(isa(image, Array{<:Colorant,2}))
            # Add the image to the vector of images
            push!(images, image);
        end;
    end;
    # Convert the images to arrays by broadcasting the conversion functions, and return the resulting vectors
    return (imageToColorArray.(images), imageToGrayArray.(images));
end;

# Functions to load the dataset
function loadTrainingDataset()
    (positivesColor, positivesGray) = loadFolderImages("data/positivos");
    (negativesColor, negativesGray) = loadFolderImages("data/negativos");
    targets = [trues(length(positivesColor)); falses(length(negativesColor))];
    return ([positivesColor; negativesColor], [positivesGray; negativesGray], targets);
end;
loadTestDataset() = ((colorMatrix, grayMatrix) = loadFolderImages("data/test"); return colorMatrix, grayMatrix; );

# Function to set a red box on a window on a color image represented as a 3D Float64 Array
function setRedBox!(testImage::Array{Float64,3}, minx::Int64, maxx::Int64, miny::Int64, maxy::Int64)
    @assert(size(testImage,3)==3);
    @assert((minx<=size(testImage,2)) && (maxx<=size(testImage,2)) && (miny<=size(testImage,1)) && (maxy<=size(testImage,1)));
    @assert((minx>0) && (maxx>0) && (miny>0) && (maxy>0));
    testImage[miny, minx:maxx, 1] .= 1.;
    testImage[miny, minx:maxx, 2] .= 0.;
    testImage[miny, minx:maxx, 3] .= 0.;
    testImage[maxy, minx:maxx, 1] .= 1.;
    testImage[maxy, minx:maxx, 2] .= 0.;
    testImage[maxy, minx:maxx, 3] .= 0.;
    testImage[miny:maxy, minx, 1] .= 1.;
    testImage[miny:maxy, minx, 2] .= 0.;
    testImage[miny:maxy, minx, 3] .= 0.;
    testImage[miny:maxy, maxx, 1] .= 1.;
    testImage[miny:maxy, maxx, 2] .= 0.;
    testImage[miny:maxy, maxx, 3] .= 0.;
    return nothing;
end;


# Function to set a red box on a window on a greyscale image represented as a 2D Float64 Array
function setBlackBox!(testImage::Array{Float64,2}, minx::Int64, maxx::Int64, miny::Int64, maxy::Int64)
    @assert((minx<=size(testImage,2)) && (maxx<=size(testImage,2)) && (miny<=size(testImage,1)) && (maxy<=size(testImage,1)));
    @assert((minx>0) && (maxx>0) && (miny>0) && (maxy>0));
    testImage[miny, minx:maxx] .= 0.;
    testImage[maxy, minx:maxx] .= 0.;
    testImage[miny:maxy, minx] .= 0.;
    testImage[miny:maxy, maxx] .= 0.;
    return nothing;
end;



# # Load the dataset
(colorDataset, grayDataset, targets) = loadTrainingDataset();
# # Display an example of image
#display(colorDataset[170]);
# # Load the final test images
colorTestDataset, grayTestDataset = loadTestDataset();
# # Put a red box on these coordinates
#setRedBox!(colorTestDataset[1], 10, 100, 10, 200);
# # Display this image
#display(colorTestDataset[1]);


using Statistics


function featureExtraction(window::Array{Float64,2})
    # Por ejemplo, puedes calcular la media y la desviación estándar de los valores de los píxeles
    features = [mean(window[:]) std(window[:])]
    ventanaUmbralizada = window.<=mean(window, dims=2)*0.85;
    
    # Etiquetar los componentes conectados
    labels = ImageMorphology.label_components(ventanaUmbralizada, trues(3,3))
    
    # Calcular el número máximo de etiquetas
    max_labels = maximum(labels)
    
    
    #Para saber el porcentaje del ancho y del alto total de la ventana que ocupa cada objeto, esto se puede saber mediante
    ancho = mean([mean(sum(labels.==label, dims=1).>0) for label in 1:maximum(labels)])
    alto = mean([mean(sum(labels.==label, dims=2).>0) for label in 1:maximum(labels)])

    # Aquí puedes implementar la extracción de características en escala de grises

    features = [mean(window[:]) std(window[:]) mean(ancho) mean(alto) max_labels]

    return features
end

function featureExtraction(window::Array{Float64,3})
    # Aquí puedes implementar la extracción de características en color
    # Por ejemplo, puedes calcular la media y la desviación estándar de los valores de los canales R, G y B
    red_channel = window[:,:,1]
    green_channel = window[:,:,2]
    blue_channel = window[:,:,3]
    features = [mean(red_channel[:]) std(red_channel[:]) mean(green_channel[:]) std(green_channel[:]) mean(blue_channel[:]) std(blue_channel[:])]
    return features
end

featureExtraction(windowRGB::Array{Float64,3}, windowGray::Array{Float64,2}) = [featureExtraction(windowGray) featureExtraction(windowRGB)];

using DelimitedFiles

using ScikitLearn:predict

function detectar_matricula(ventana::Array{Float64,3},ventanagris::Array{Float64,2}, modelo_final::Any)

    entradas = vcat(featureExtraction(ventana, ventanagris));

    if any(isnan.(entradas)) == true
        return prediccion=false
    else
        prediccion = predict(modelo_final, (entradas))
        
    end
    #prediccion = predict(modelo_final, (entradas))


    return prediccion
end
