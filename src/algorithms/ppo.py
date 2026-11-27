import jax
import jax.numpy as jnp
import optax
import numpy as np
import jax.scipy as jsp
N,T = 32,128
GAMMA,LAMBDA = .995,.95

def init_net(k):
    ks=jax.random.split(k,3)
    return [(jax.random.normal(k,(a,b))*jnp.sqrt(2/a),jnp.zeros(b)) for k,a,b in zip(ks,[70,128,128],[128,128,3])]
def policy(p,x):
    for w,b in p[:-1]: x=jnp.tanh(x@w+b)
    w,b=p[-1]; y=x@w+b
    return y[...,:2],y[...,2]
def logp(mu,z):
    return jnp.sum(-.5*((z-mu)/.6)**2-jnp.log(.6)-.5*jnp.log(2*jnp.pi),axis=-1)
# Ratio uses latent Gaussian density; tanh Jacobian cancels for fixed actions.
optimizer=optax.chain(optax.clip_by_global_norm(.5),optax.adam(3e-4))
@jax.jit
def advantages(r,d,v,last):
    nv=jnp.concatenate([v[1:],last[None]],axis=0)
    delta=r+GAMMA*(1-d)*nv-v
    def f(a,x):
        delta,d=x; a=delta+GAMMA*LAMBDA*(1-d)*a;return a,a
    _,a=jax.lax.scan(f,jnp.zeros(N),(delta,d),reverse=True)
    return a,a+v
@jax.jit
def update(p,opt,batch):
    x,z,old,v,a,target=batch
    def loss(p):
        mu,val=policy(p,x); ratio=jnp.exp(logp(mu,z)-old)
        actor=-jnp.mean(jnp.minimum(ratio*a,jnp.clip(ratio,.8,1.2)*a))
        critic=.5*jnp.mean((val-target)**2)
        return actor+.5*critic
    l,g=jax.value_and_grad(loss)(p); u,opt=optimizer.update(g,opt,p)
    return optax.apply_updates(p,u),opt,l
