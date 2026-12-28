from numpy import*
X=pad(X,2)
f=fft.fftn
d=gradient
a,b=sign(f(X)[[0,1],[1,0]])
j,i=mgrid[-2:3,:3]
p=argmax([*b'2r0X{<k(W$kH@<]0] U8<3pfDgzpP$Lc1Tc9]+Z5+;)XI-/$YeG|:k5kjQZ[m8D8,!dSIp#(@/4Xw|-(o.WPX(aQ<tK)~"c!7U}QL7"-+dzyT]_S6mAVo%$1']**c_[11:73]@(f(X*d(d(X)))[1:,:,j,i]/a**i/b**j).ravel().view('d'))