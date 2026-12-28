from numpy import*
X=pad(X,2)
f=fft.fftn
d=gradient
a,b=sign(f(X)[[0,1],[1,0]])
j,i=mgrid[-2:3,:3]
p=argmax([*b'4^(>VJFz.*vhB rl:jnt^2BD(|^J8:f*Q*(jj6j66BL &f&BVdBfiff$^:Rr2n*JtNBkVDZH"^r(6(jnBf&Z$4ODj^25NJ8<~a-&tH^RZf^pzn8j:l5~j88^DrvNtJfrj$R6BBjjD:NkzBOn*^nF<[7Q$"BrzRrvL^yjRrfBTa^6fb24~*~F']**c_[11:3828]@(f(X*d(d(X)))[:,:,j,i]/a**i/b**j).ravel().view('d'))