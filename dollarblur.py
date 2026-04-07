import math
import numpy as np
from PIL import Image


#converts txt to image and returns matrix
def image(file_path):
    with open(file_path, 'r') as file:
       lines = file.readlines()
       matrix = []
       for line in lines:
           matrix.append([float(x) for x in line.split()])       
    matrix = np.array(matrix, dtype=float)

    img = Image.fromarray(np.clip(matrix, 0, 255).astype(np.uint8))
    img.save(f"input.png")
    return matrix


#calculates function
def f(lam, A, x, d):
   return np.transpose(x)@(np.transpose(A)@A + lam**2*np.eye(220))@x - 2*np.dot( np.transpose(x), np.transpose(A)@d ) + np.dot( np.transpose(d),d )


#calculates gradient
def g(lam, A, x, d):
   return np.array( 2*(np.transpose(A)@A + lam**2*np.eye(220))@x - 2*np.transpose(A)@d )


#conjugate gradient fletcher reeves method
def conjgrad(lam, A, x0, d):
  
   fx = f(lam, A, x0, d)
   gx = g(lam, A, x0, d)
   p = -gx
   x =  x0.astype(float)


   #checking convergence conditions
   while math.sqrt( np.dot( gx, gx ) ) >= 10**(-3) :
       ak = 1.0


       #backtracking line search to update alpha, checking armijo conditions
       while f(lam, A, x + ak*p, d ) > fx + np.dot( 0.01*ak*p ,gx )  :
           ak *= 0.5
      
       #update x and reevaluate functions
       x += ak*p
       gk = gx #save old value as gk, new value gx
       gx = g(lam, A, x, d)
       fx = f(lam, A, x, d)


       #check and update p
       beta = np.dot( np.transpose(gx), np.transpose(gx)  )/  np.dot( gk , gk )
       if np.dot( gx , -gx+beta*p ) >= 0:
           beta = 0
       p = -gx + beta*p
   return x

def make_B(n):
    B = np.zeros((n, n))
    for i in range(n):
        B[i, i] = 0.5
        if i > 0:
            B[i, i-1] = 0.25
        if i < n-1:
            B[i, i+1] = 0.25
    return B


def tikhonov( lam, D ):
    B = make_B(220)
    A = np.linalg.matrix_power(B, 25)
    i = 0
    X = np.zeros((220,520))


  #for loop iteraties through the columns
    for i in range(520):
        dcol = D.T[i]
        x0 = np.zeros(220)
        xi = conjgrad(lam, A, x0, dcol)
        X[:, i] = xi 

   #converts matrix to image
    X = np.clip(X, 0, 255).astype(np.uint8)
    img = Image.fromarray(X)
    img.save(f"output{lam}.png")


for lam in [ 0.005]:
    tikhonov(lam, image('dollarblur.txt'))
