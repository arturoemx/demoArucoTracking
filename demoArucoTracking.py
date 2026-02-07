#! /usr/bin/env python3
#encoding: utf-8


import numpy as np
import cv2 
import cv2.aruco as ar 
import sys
from Rodrigues import *


"""
 Determina si el parámetro s es un entero.
"""
def isInteger (s):
   try:
      int(s)
      return True
   except ValueError:
      return False

"""
 Esta función normaliza una matriz que contiene 
 coordenadas homogeneas en 2D (P2).
"""
def normP2H(P):
   (r,c)=P.shape
   for i in range(c):
      P[:,i] /= P[2,i]

"""
 Esta función escala las coordenadas homogeneas almacenadas como columnas
 en la matriz P usando un factor de escala S, sin modificar el centroide de
 las coordenadas.
"""
def pScale(P, s):
   normP2H(P)
   mP = np.mean(P,axis=1)
   H = np.array([[s, 0, (1-s)*mP[0]],[0, s, (1-s)*mP[1]],[0, 0, 1]])
   return np.dot(H, P)

"""
 Esta funcion dibuja en la matriz de imagen img un marco de referencia con
 pose definida por la matriz de rotación R y el vector de Translación T.
 El parámetro K corresponde a la matriz de parámetros intrínsecos de la
 cámara, mientras que el parámetro fact es un factor de escala que determina
 el támaño de los ejes.
"""
def drawAxes(img, K, R, T, fact=1.):
   ax3 = np.array([[0, fact,    0,    0],\
                  [ 0,    0, fact,    0],\
                  [ 0,    0,    0, fact],\
                  [ 1,    1,    1,    1]], dtype='double')

   ax2 = np.dot(K, np.dot(np.concatenate([R,T], axis=1), ax3))

   normP2H(ax2)

   C = (int(ax2[0, 0]), int(ax2[1, 0]))
   X = (int(ax2[0, 1]), int(ax2[1, 1]))
   Y = (int(ax2[0, 2]), int(ax2[1, 2]))
   Z = (int(ax2[0, 3]), int(ax2[1, 3]))
      
   cv2.line(img, (C[0],C[1]), (X[0], X[1]), (0, 0, 255), 5)
   cv2.line(img, (C[0],C[1]), (Y[0], Y[1]), (0, 255, 0), 5)
   cv2.line(img, (C[0],C[1]), (Z[0], Z[1]), (255, 0, 0), 5)

argc = len(sys.argv)

# Abre el flujo en donde vienen 
if argc < 2:
   print("Es necesario pasa un parámetro")
   exit(1)
else:
   videoDevice = sys.argv[1]

if isInteger(videoDevice):
   camera = cv2.VideoCapture(int(videoDevice))
   if len(sys.argv) > 3:
      col = int(sys.argv[2]);
      ren = int(sys.argv[3]);
      cv2.VideoCapture.set(camera, cv2.CAP_PROP_FRAME_WIDTH, col)
      cv2.VideoCapture.set(camera, cv2.CAP_PROP_FRAME_HEIGHT, ren)
else:   
   camera = cv2.VideoCapture(videoDevice)

arParams = ar.DetectorParameters()

arDict = ar.getPredefinedDictionary(ar.DICT_5X5_250)

"""

 Definimos la matriz de calibración K

 Dado que por convención las coordenadas en la imagen tienen una
 reflexión en el eje vertical (y=-y), describimos la matriz de calibración
 convencional de la siguiente manera:
    
       [ 1  0  0] [ fx  0  0 ] [ 1  0  Cx ]   [ fx   0   Cx ]
   K = [ 0 -1  0] [  0 fy  0 ] [ 0  1 -Cy ] = [  0 -fy   Cy ]
       [ 0  0  1] [  0  0  1 ] [ 0  0   0 ]   [  0   0    1 ]

 Donde el tercer termino representa una transformación que traslada las
 coordenadas del origen de la imagen al centro óptico de la cámara, el
 segundo termino corresponde a la conversión a pixeles que hacemos de las
 unidades en que está definida las coordenadas 3D de la escena y el primer
 término corresponde a la reflexión que debemos hacer del eje y para
 tener un sistema de mano derecha.

"""
K = np.array([[7.7088501972877009e+02, 0., 4.1314303754416437e+02],\
             [0., 7.7088501972877009e+02, 3.1110533152201032e+02],\
             [0., 0., 1.]],ndmin=2,dtype='double')

distCoeffs = np.array([8.9210483284333356e-02, 2.6034337088111797e-01,\
                       7.9845152882087624e-04, -2.4583276063748698e-03,\
                       -2.6890088400576384e+00],ndmin=2,dtype='double').T
# side es el tamaño del marcador Aruco en metros.
# En este caso, el tamaño es de 7.9cmx.79cm.
# side2 es la mitad del tamaño.
side = 0.079
side2 = side/2

sFact = 1.5

# Esta matriz de 4x4 almacena las coordenadas homogeneas 3D en metros de
# las esquinas del marcador aruco con respecto a un marco de referencia
# centrado en el marcador. Nótese que los ejes X y Y del marco de referencia
# son paralelos a los lados del marcador, y que el plano XY yace exactamente
# sobre el plano que pasa por el marcador, por eso los componentes Z de las
# coordenadas son iguales a 0. 
P3 = np.array([[-side2,  side2, side2, -side2, -side],\
              [ -side2, -side2, side2,  side2, -side],\
              [      0,      0,     0,      0,     0],
              [      1,      1,     1,      1,     1]], dtype='double')

# Esta matriz se construye eliminando el tercer renglon de P3
# Esto es, son coordenadas homogeneas 2D en metros de las esquinas del marcador.
P2 = np.concatenate((P3[:2,:],np.reshape(P3[3,:],(1,5))))

# Esta es la función Dummy que utilizamos para mapear las coordenadas homogeneas en 3D
# a coordenadas No homogeneas en 3D Rotadas y transladadas, i.e. Transforma la matriz
# de Transformaciones de cuerpo rígido ∈ SE(3) [R,T;0,0,0,1]_{3x3} a [R,T]_{3x4}. 
Dummy = np.concatenate((np.eye(3),np.zeros((3,1))),axis=1)

# El numero de frames por segundo en que fueron capturadas las imágenes
FPS=30
DELAY=1000//FPS
dt =1./FPS

if camera.isOpened():
   cv2.namedWindow('Aruco')
   cont = 0
   R1=np.eye(3);
   T1=np.zeros((3,1))
   while True:
      etval, img = camera.read()
      if etval == True:
         # Detectamos los marcadores mCorners va a contener coordenadas
         # de las esquinas de los marcadores encontrados.
         (mCorners, mIds, mRejected) = ar.detectMarkers(img, arDict, parameters=arParams)
         arImg = img.copy()
         if mIds != None:
            (vR, vT, _objsPoints) = ar.estimatePoseSingleMarkers(mCorners, side, K, distCoeffs)
            
            # Extraemos la magnitud de la rotación en radianes (theta) del vector de rotación vR
            # y normalizamos este. Esto es util para obtener una matriz de Rotación.
            rotV = vR[0]
            theta = np.linalg.norm(rotV)
            rotV = rotV / theta
            
            # Calculamos la matriz de rotación a partir de vR
            # Véase sección 2.4.1 de "An Invitation of 3D Vision",
            # formula 2.18, pp. 30.
            R1 = RodriguesRot(vR[0].T)

            # definimos el vector de rotación como un vector columna.
            T1 = np.reshape(vT, (3,1))

            # Construimos una matriz G ∈ SE(3), que contiene la pose de la cámara
            # con respecto al marcador.
            # Véase sección 2.3.2 de "An Invitation of 3D Vision",
            # Teorema 2.9, pp. 27.
            G = np.concatenate((np.concatenate((R1,vT[0].T), axis=1),np.array([0,0,0,1],ndmin=2)))
            
            # Construye la matriz de proyección H_{3x4}
            # que contiene el modelo pin-hole de la cámara: H = K * Dummy * [R,T;0,0,0,1]
            # Esta funcion mapea coordenadas homogeneas en 3D
            # a coordenadas homogeneas en 2D. 
            H = np.concatenate((G[:3,:2],np.reshape(G[:3,3],(3,1))),axis=1)
            H = np.dot(K, H) 
            H = H/H[2,2]

            # Proyectamos los puntos P2 que definen el marcador al plano de la imagen
            # (ppP), definimos sP como los puntos pP escalados por un factor pScale.
            pP = np.dot(H, P2)
            normP2H(pP)
            sP = pScale(pP, sFact)

            # Dibujamos dichos puntos (pP) y el contorno del marcador alredor del mismo
            # en la imagen.
            sReg = np.zeros((4,2),np.int32)
            for i in range(4):
               center  = [int(np.round(x)) for x in [pP[0,i],pP[1,i]]]
               sReg[i,:] = [int(np.round(x)) for x in [sP[0,i],sP[1,i]]]
               cv2.circle(arImg, center, 5, (255,0,255), 3)
            sReg = np.reshape(sReg, (-1, 1, 2))
            cv2.polylines(arImg, [sReg], True, (255,0,128))


            # Dibujamos un contorno alrededor del marcador aruco.
            ar.drawDetectedMarkers(arImg, mCorners, mIds)

            # Dibujamos el marco de referencia 3D del sistema sobre el 
            # marcador aruco
            drawAxes(arImg, K, R1, T1, 0.075);
            if cont > 0:
               # Estimamos la velocidad de rotación de la cámara
               # Véase sección 2.3.2 de "An Invitation of 3D Vision",
               # formula 2.10, pp..26.
               dR = (R1 - R0)/dt
               omega = np.dot(dR,R1.T)

               # Construimos la matriz xi que corresponde a la derivada de H (H ∈ SE(3)).
               # Véase sección 2.4.2 de "An Invitation of 3D Vision",
               # fórmula 2.20, pp. 32.
               v = (T1-T0)-np.dot(omega, T1)
               xi=np.concatenate((np.concatenate((omega, v),axis=1),np.zeros((1,4))))

               # Estimamos donde podría estar en márcador en la siguiente imagen.
               # Véase en la sección 2.4.2 de "An Invitation of 3D Vision",
               # el desarrollo posterior a la fórmula 2.20, pp. 32.
               G_next = np.dot(np.eye(4)+xi*dt,G)
               H_next = np.concatenate((G_next[:3,:2],np.reshape(G_next[:3,3],(3,1))),axis=1)
               H_next = np.dot(K, H_next)
               H_next /= H_next[2,2]
               Htran = np.dot(H_next, np.linalg.inv(H))

               # Proyectamos los puntos estimados en el plano de la imagen
               pP_next = np.dot(H_next, P2)
               normP2H(pP_next)
               sP_next = np.dot(Htran, sP)
               normP2H(sP_next)

               # Graficamos la región donde esperamos se encuentre el marcador
               # en la siguiente imagen, así como flechas indicando la velocidad
               # en 2D de las esquinas del marcadores.
               sReg = np.zeros((4,2),np.int32)
               arrowFact = 10
               for i in range(4):
                  center = [int(np.round(x)) for x in [pP[0,i], pP[1, i]]]
                  center_next = [int(np.round(x)) for x in [pP_next[0,i], pP_next[1, i]]]
                  arrowEnd = [arrowFact*(center_next[0]-center[0])+center[0], arrowFact*(center_next[1]-center[1])+center[1]]
                  sReg[i,:] = [int(np.round(x)) for x in [sP_next[0,i],sP_next[1,i]]]
                  cv2.circle(arImg, center_next, 7, (0,255,255), 1)
                  cv2.arrowedLine(arImg, center, arrowEnd, (96, 96, 96), 3, cv2.LINE_AA, 0, 0.2)
               sReg = np.reshape(sReg, (-1, 1, 2))
               cv2.polylines(arImg, [sReg], True, (0, 255, 128))

         else:
            cont = 0

         cont += 1
         cv2.imshow('Aruco', arImg);
         R0 = R1
         T0 = T1
      else:
         break

      key = cv2.waitKeyEx(DELAY) & 0x000000FF
      changeFPS = False
      if key == 27:
            break
      elif chr(key) == 'a' and FPS > 1:
            FPS -= 1
            changeFPS = True
      elif chr(key) == 'd':
            FPS += 1
            changeFPS = True
      elif chr(key) == 'q':
         if FPS > 10:
               FPS -= 10
         else:
               FPS = 1
         changeFPS = True
      elif chr(key) == 'e':
            FPS += 10
            changeFPS = True

      if changeFPS == True:
         DELAY=1000//FPS
         dt =1./FPS
         print ("FPS = ", FPS)
   camera.release()
   cv2.destroyWindow('Aruco')


