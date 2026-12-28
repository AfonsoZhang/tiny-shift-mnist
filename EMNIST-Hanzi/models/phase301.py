from numpy import*
X=pad(X,2)
f=fft.fftn
d=gradient
a,b=sign(f(X)[[0,1],[1,0]])
j,i=mgrid[-2:3,:3]
p=argmax([*b'2rOJ&LD$>rR6jJl^6(:JR8|f}4~^<H(DN:ft(M3d0>^(bZQkr>uBZcO9j8;2Dn6&HJr3vpZH(>dlpj>3$rN&*^T*P4$9$".ZYR3^f?3>zrzkYM^vzJ?YD#~$']**c_[11:3828]@(f(X*d(d(X)))[1:,:,j,i]/a**i/b**j).ravel().view('d'))