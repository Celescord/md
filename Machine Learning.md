# Machine learning

机器学习 (Machine Learning)
    ├── 传统算法（决策树、SVM、KNN等）
    └── 深度学习 (Deep Learning)
            └── 深层神经网络 (Deep Neural Networks)
                    ├── 深度前馈网络 (DNN)
                    ├── 卷积神经网络 (CNN)
                    ├── 循环神经网络 (RNN)
                    ├── Transformer
                    └── 生成对抗网络 (GAN)

### Introduction

- ###### What is Machine learning?

> Field of study that gives computers the ability to learn without being explicitly programmed.
>
> Arthur Samuel (1959)

- ###### Machine learning algorithms

  - **Supervised learning**:  Learn from data labeled with the "right answer"(used most in real-world applications & rapid advancements)

  - **Unsupervised learning**:  Find something interesting in unlabeled data
  - **Recommender systems**
  - Reinforcement learning

- ###### Types of supervised learning algorithm
  
  - Regression: Predict a number from infinitely many possible outputs
  - Classification: Predict categories from small number of possible outputs

- ###### Types of Unsupervised learning algorithm

  - Clustering: Group similar data points together
  - Anomaly detection: Find unusual data points
  - Dimensionality reduction: Compress data using fewer numbers

### Terminology

| Dataset                   | Purpose                               | Frequency                       |
| ------------------------- | ------------------------------------- | ------------------------------- |
| training set              | parameters fitting                    | each epoch                      |
| (cross)validation/dev set | model selecting                       | after each epoch(cross-in turn) |
| test set                  | final unbiased performance evaluation | once                            |

> Select $\min\limits_{\mathbf{w},b}J_{test}$ model is likely to be optimistic(lower) estimate of generalization error for extra parameter chosen
>
> always select $\min\limits_{\mathbf{w},b}J_{cv}$ model, estimate generalization error using $J_{test}$

notation `x`: feature("input" variable)

notation `y`: target("output" variable)

notation `ŷ`: prediction

notation `m`: number of training examples

notation `n`: number of training features

(x, y): single training example

(x^(i)^, y^(i)^): i^th^ training example

error: the difference between prediction ŷ and target y

loss function: measures how well on one training example, is the cost for a single data point

cost function: measures how well a specific set of parameters fits the training data

generalization: fits training set pretty well

underfit: not fit the training set well, high bias

overfit: fits the training set extremely well, but not generalize well to new example, predictions with high variance

| Condition | Characteristic | Pattern                       | Fix                                                          |
| --------- | -------------- | ----------------------------- | ------------------------------------------------------------ |
| underfit  | high bias      | $J_{train}\uparrow$           | get additional features、 decrease $\lambda$                 |
| overfit   | high variance  | $J_{cv}>>J_{train}\downarrow$ | get more training data、use fewer features、increase $\lambda$ |

> if a learning algorithm suffers from high bias, getting more training data will not help much

one hot encoding: if a categorical feature can take on k (discrete) values, create k binary features

### Decision Tree

1. Start with all examples at the root node

2. Calculate information gain for splitting on all possible features, and pick the one with the highest information gain

3. Split dataset according to the selected feature, and create left and right braches of the tree

4. Keep repeating splitting process until stopping criteria is met

   - node is one class

   - split will exceeding maximum depth
   - information gain from additional splits is less than threshold
   - number of examples in node is below a threshold

##### Entropy

measures the impurity or randomness in a dataset

$H(p_1)=-p_1log_2(p_1)-(1-p_1)log_2(1-p_1)$

##### Information gain

measures the reduction in entropy after splitting a dataset on a feature

$H(p_1^{root})-(w^{left}H(p_1^{left})+w^{right}H(p_1^{right})), w=\frac{\text{branch_sample}}{\text{root_sample}}$

> criteria for stopping split any further in case that unnecessarily spilt risking the overfitting
>
> for continuous features, sort all examples, take all the midpoints for consideration of threshold

##### Regression Tree

 for continuous variable,  measure the reduction in variance

$V(p_1^{root})-(w^{left}V(p_1^{left})+w^{right}V(p_1^{right}))$

##### Tree ensemble

> Tree are highly sensitive to small changes of the data

a combination of multiple decision trees that work together to make predictions, typically achieving better accuracy and stability than a single tree

##### Random Forest(Bagging)

- Use sampling with replacement to create a new training set
- Train a decision tree on the new dataset
- At each split, only consider a random subset of features
- Average predictions(regression) or majority vote(classification)

> the sampling replacement procedure causes the random forest algorithm to explore a lot of small changes to the data already, and any little change further to the training set makes it less likely to have a huge impact on the overall output

##### XGBoost(eXtreme Gradient Boosting)

instead of picking from all samples with equal probability, pick misclassified examples for previously trained trees more likely

- Open source implementation of boosted trees
- Fast efficient implementation
- Good choice of default splitting criteria and for when to stop splitting
- Built in  regularization to prevent overfitting
- Highly competitive algorithm for mechine learning

## Supervised Learning

### KNN(K-Nearest Neighbors)

> a supervised learning algorithm used for classification and regression. It works based on the principle that similar data points tend to be close to each other

1. Choose K - Select the number of neighbors

2. Compute distances - Calculate distance between the test sample and all training samples

   Minkowski Distance: $d(\mathbf{x},\mathbf{y})=(\sum_\limits{i=1}^n|x_i-y_i|^p)^{(1/p)}$

3. Select K neighbors - Find the K closest training samples

4. Majority vote - For classification: assign the most common class among K neighbors

5. Return prediction - Output the predicted class (or value for regression)

### Naive Bayes

1. Core Idea (Bayes' Theorem)

   $P(y|x_1,\dots,x_n)=\dfrac{P(y)\cdot P(x_1,\dots,x_n|y)}{P(x_1,\dots,x_n)}$

2. Naive Assumption (Conditional Independence)
   given the class y all features are independent: $P(x_1,\dots,x_n|y)=\prod_\limits{i=1}^n P(x_i|y)$

3. Training Phase

   calculate prior: $P(y_i)=\frac{N(y_i)}{N(y)}$
   calculate conditional Probabilities(likelihood)

   - Discrete features: Frequency & Laplace smoothing
     $P(x_i|y)=\dfrac{N(x_i,y)+\alpha}{N(y)+\alpha \cdot n}$
   - Continuous features: Gaussian PDF
     $f(x_i|y)=\dfrac{1}{\sqrt{2\pi}\sigma_y}e^{-\dfrac{(x_i-\mu_y)^2}{2\sigma_y^2}}$

4. Predicition Phase

   calculate score: $\text{score}(y)=P(y)\cdot\prod_\limits{i=1}^n P(x_i|y)$
   since denominator $P(x_1,\dots,x_n)$ is the same for all classes, return class with highest score:
   $\hat{y}=\arg\max\limits_{y}\prod_\limits{i=1}^n \text{score}(x_i|y)$

### Regression

------

Linear regression model: $f_{w,b}(x^{(i)}) = wx^{(i)} + b$

Mean Squared Error(MSE): $J(w,b) = \frac{1}{2m} \sum\limits_{i = 1}^{m} (f_{w,b}(x^{(i)}) - y^{(i)})^2$

Multiple linear regression model: $f_{\mathbf{w},b}(\mathbf{x}) = \mathbf{w} \cdot \mathbf{x} + b$

> The squared error cost function for linear regression is a **convex** function, and it cannot have any local minima other than the single global minimum
>
> Gradient descent on a convex function, one nice property is that so long as learning rate is chosen appropriately, it will always converge to the global minimum

#### Algorithm

##### Gradient Descent for Linear Model

Simultaneously update w and repeat until convergence {

$w_j = w_j-\alpha\frac{\partial}{\partial w_j}J(\mathbf{w},b)=w_j-\alpha\frac{1}{m}\sum\limits_{i=1}^{m}(f_{\mathbf{w},b}(\mathbf{x}^{(i)})-y^{(i)})\cdot x_{j}^{(i)},j = 1,2,...,n$

$b=b-\alpha \frac{\partial}{\partial b}J(\mathbf{w},b)=b-\alpha\frac{1}{m}\sum\limits_{i=1}^{m}(f_{\mathbf{w},b}(\mathbf{x}^{(i)})-y^{(i)})$

} update $\min \limits_{\mathbf{w},b}J(\mathbf{w},b)$

> $\alpha$: **Learning rate** controls the step size of each update (positive decimal between 0 and 1)
>
> Gradient descent can reach local minimum with fixed learning rate
>
> **Batch** gradient decent: Each step of gradient descent uses all the training examples
>
> mini-batch: each epoch uses part of samples

##### Adam Algorithm(Adaptive Moment Estimation)

- if parameters keep moving in same direction, increase learning rate
- if parameters keep oscillating, reduce learning rate
- typically works much faster than gradient descent

1. gradient: $g=\nabla L(w)$
2. first moment: $m=\beta_1\cdot m+(1-\beta_1)g$
3. secondary moment: $v=\beta_2\cdot v+(1-\beta_2)g^2$
4. deviation corrections: $\hat{m}=\frac{m}{1-\beta_1^t}\\\hat{v}=\frac{v}{1-\beta_2^t}$
5. update parameters: $w=w-\eta \cdot\frac{\hat{m}}{\sqrt{\hat{v}}+\epsilon}$

> attenuation rate: $\beta_1=0.9, \beta_2=0.999$

##### Normal Equation

✅Only for linear regression

✅Solve for w,b without iterations

❌Doesn't generalize to other learning algorithm

❌Slow when number of features is large(> 10000)

⚠️Normal equation method may be used in machine learning libraries that implement linear regression

⚠️Gradient descent is the recommended method for finding parameters w,b

##### scikit-learn

`fit_transform` = `fit`+ `transform` for training set

 `transform` for test set

#### Feature Engineering

Using intuition to design new features, by transforming or combining original features

##### Feature Scaling

- Dividing by the maximum
- Mean normalization:$\frac{x-\mu}{max-min}$
- <u>Z-score normalization:$\frac{x-\mu}{\sigma}$</u>

> Normalize the data with the mean and standard deviation derived when the training data was normalized
>
> always normalization or data-clip on logistic regression in case log function overflow cause cost function `nan`

##### Gradient Descent for Convergence

- Learning curve is level off and no longer decrease much
- Cost function decrease by $\le \epsilon$ in one iteration

##### Learning Rate

- if $\alpha$ is too small $\longrightarrow$ Gradient descent may be slow
- if $\alpha$ is too large $\longrightarrow$ Gradient descent may overshoot(never reach minimum)  even diverge(fail to converge)

> Pick the learning rate slightly smaller than the largest reasonable value

### Classification

------

#### Logistic Regression

$f_{\mathbf{w},b}(\mathbf{x})=P(y=1|\mathbf{x};\mathbf{w},b)=\underbrace{\frac{1}{1+e^{-(\mathbf{w}\cdot\mathbf{x}+b)}}}_\text{sigmoid()},0<f_{\mathbf{w},b}<1$

> Probability that y is 1, given input $\mathbf{x}$, parameters $\mathbf{w},b$

##### Decision Boundary

> Surface(line/curve) that separates different classes predicted by a machine learning model

##### Logistic Loss function

> **Loss** is a measure of the difference of a single example to its target value while the **Cost** is a measure of the losses over the training set
>
> while squared error cost function for logistic regression is **non-convex**

$L(f_{\mathbf{w},b}(\mathbf{x}^{(i)}),y^{(i)})=\begin{cases}
-log(f_{\mathbf{w},b}(\mathbf{x}^{(i)})),y^{(i)}=1\\-log(1-f_{\mathbf{w},b}(\mathbf{x}^{(i)})),y^{(i)}=0
\end{cases}$as cross-entropy loss function:

$L(f_{\mathbf{w},b}(\mathbf{x}^{(i)},y^{(i)})=-y^{(i)}log(f_{\mathbf{w},b}(\mathbf{x}^{(i)}))-(1-y^{(i)})log(1-f_{\mathbf{w},b}(\mathbf{x}^{(i)}))$

$J(\mathbf{w},b)=\frac{1}{m}\sum\limits_{i=1}^m[L(f_{\mathbf{w},b}(\mathbf{x}^{(i)},y^{(i)})]=-\frac{1}{m}\sum\limits_{i=1}^{m}[y^{(i)}log(f_{\mathbf{w},b}(\mathbf{x}^{(i)}))+(1-y^{(i)})log(1-f_{\mathbf{w},b}(\mathbf{x}^{(i)}))]$

> Loss is lowest when $f_{\mathbf{w},b}$ predicts close to the true label $y^{(i)}$
>
> the further prediction is from target, the higher the loss

##### Gradient Descent for Logistic Regression

repeat until convergence {

$w_j = w_j-\alpha\frac{\partial}{\partial w_j}J(\mathbf{w},b)=w_j-\alpha\frac{1}{m}\sum\limits_{i=1}^{m}(f_{\mathbf{w},b}(\mathbf{x}^{(i)})-y^{(i)})\cdot x_{j}^{(i)},j = 1,2,...,n$

$b=b-\alpha \frac{\partial}{\partial b}J(\mathbf{w},b)=b-\alpha\frac{1}{m}\sum\limits_{i=1}^{m}(f_{\mathbf{w},b}(\mathbf{x}^{(i)})-y^{(i)})$

} simultaneous update $\min \limits_{\mathbf{w},b}J(\mathbf{w},b)$

#### Multiclass Classification

Multiclass: each sample belongs to **exactly one** category out of K possibilities, target y can take on more than 2 possible values

 Multi-label: sample can belong to any subset of K categories simultaneously.

##### Softmax Regression Algorithm

> a generalization of logistic regression algorithm to the multiclass classification context

$z_j=\vec{w}_j\cdot\vec{\mathbf{x}}+b_j,\ j=1,\cdots,N$

$a_j=\dfrac{e^{z_j}}{\sum\limits_{k=1}^{N}e^{z_k}}=P(y=j|\vec{x})$

$L(a_1,\cdots,a_N,y)=\begin{cases}
-log\ a_1&, y=1\\
&\vdots\\
-log\ a_N&,y=N\\\end{cases}$

##### Loss Numerical Stability

> Numerical Roundoff Errors occur because computers have finite precision when representing real numbers

$a_j=\dfrac{e^{z_j}}{\sum\limits_{i=1}^{N}e^{z_i}}=\dfrac{e^{z_j-max(\mathbf{z})}}{\sum\limits_{i=1}^{N}{e^{z_i-max(\mathbf{z})}}}$

$\underbrace{log\sum\limits_{i=1}^{N}e^{z_i}}_\text{logsumexp()}
=log\sum\limits_{i=1}^{N}e^{(z_j-max(\mathbf{z})+max(\mathbf{z}))}
=max(\mathbf{z})+log\sum\limits_{i=1}^{N}e^{(z_i-max\mathbf{(z)})}$

$L(z_j)=-log(a_j)=-log(\dfrac{e^{z_j}}{\sum\limits_{i=1}^{N}e^z_i})=max{(\mathbf{z})}+log\sum\limits_{i=1}^{N}e^{(z_i-max(\mathbf{z}))}-z_j$

#### SVM(Support Vector Machine)

> SVM is **Large margin classifer** in case of C is very large

Hyperplane: $W^TX+b=0$

$|proj_{\vec{W}}\vec{x_{i}x_0}|=|\frac{W}{||W||_2}\vec{x_{i}x_0}|
=|\frac{1}{||W||_2}·(W^T\mathbf{x}^{(i)}-W^T\mathbf{x_0})|
=|\frac{1}{||W||_2}·(W^T\mathbf{x}^{(i)}+b)|$

$\max margin(W,b)=\max \min_\limits{i=1,\dots,m}\dfrac{|W^T\mathbf{x}^{(i)}+b|}{||W||_2}\quad s.t.\quad y^{(i)}(W^Tx^{(i)}+b)>0$

$\Rightarrow\max\frac{1}{||W||_2}\quad s.t.\quad y^{(i)}(W^Tx^{(i)}+b)\ge 1$

$\Rightarrow\min||W||_2\quad s.t.\quad y^{(i)}(W^Tx^{(i)}+b)\ge 1$

$\Rightarrow\min\frac{1}{2}W^TW\quad s.t.\quad 1-y^{(i)}(W^Tx^{(i)}+b)\le 0$

$L(W,b,\lambda)=\frac{1}{2}W^TW+\sum_\limits{i=1}^m\lambda_i(1-y^{(i)}(W^Tx^{(i)}+b),\quad
\lambda_i\ne0$ if $\mathbf{x}^{(i)}\in$ [S](support vector) else $\lambda_i=0$

$\frac{\part L(W,b,\lambda)}{\part W}=0\Rightarrow W-\sum_\limits{i\in S}^m\lambda_iy^{(i)}x^{(i)}$

Soft-margin: $\min\frac{1}{2}W^TW+C\sum_\limits{i=1}^m\xi_i\quad s.t.\quad 1-y^{(i)}(W^Tx^{(i)}+b)\le\xi_i,\xi_i\ge0\iff\xi_i\ge[1-y^{(i)}(W^Tx^{(i)}+b)]_+$

| SVM parameters             | Large                                                        | Small                                                        |
| -------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| $C(\sim\frac{1}{\lambda})$ | lower bias, higher variance                                  | lower variance, higher bias                                  |
| $\sigma^2$                 | lower variance, higher bias<br />features vary more smoothly | lower bias, higher variance<br />features vary less smoothly |

> Neural network likely to work well for most of  settings, but may be slower to train than good SVM optimization
>
> SVM is a convex optimization problem that usually can find the global minimum 

### Addressing overfitting

- Collect more training examples
- Select features to include/exclude(feature selection)
- Regularization

#### Regularized linear regression

$J(\mathbf{w},b)=\frac{1}{2m}\sum\limits_{i=1}^{m}(f_{\mathbf{w},b}(\mathbf{x}^{(i)}-y^{(i)})^2+\frac{\lambda}{2m}\sum\limits_{j=1}^{n}w_j^2$

$\frac{\partial}{\partial w_j}J(\mathbf{w},b)=\frac{1}{m}\sum\limits_{i=1}^{m}(f_{\mathbf{w},b}(\mathbf{x}^{(i)})-y^{(i)})\cdot x_{j}^{(i)}+\frac{\lambda}{m}w_j$

$\begin{aligned}
w_j&=w_j-\alpha\frac{\lambda}{m}w_j-\alpha\frac{1}{m}\sum\limits_{i=1}^{m}(f_{\mathbf{w},b}(\mathbf{x}^{(i)})-y^{(i)})\cdot x_{j}^{(i)}\\
&=w_j(1-\alpha\frac{\lambda}{m})-\frac{\alpha}{m}\frac{\part{J(\mathbf{w},b)}}{\part{w_j}}
\end{aligned}$

$b=b-\alpha \frac{\partial}{\partial b}J(\mathbf{w},b)=b-\alpha\frac{1}{m}\sum\limits_{i=1}^{m}(f_{\mathbf{w},b}(\mathbf{x}^{(i)})-y^{(i)})$

> $\lambda$: regularization parameter, parameter b can be excluded regularization

#### Regularized logistic regression

$J(\mathbf{w},b)=-\frac{1}{m}\sum\limits_{i=1}^{m}[y^{(i)}log(f_{\mathbf{w},b}(\mathbf{x}^{(i)})+(1-y^{(i)})log(1-f_{\mathbf{w},b}(\mathbf{x}^{(i)}))]
+\frac{\lambda}{2m}\sum\limits_{j=1}^{n}w_j^2$

## Unsupervised Learning

### Clustering

------

#### K-means

cost function(distortion): $J(c^{(1)},\dots,c^{(m)},\mu_1,\dots,\mu_K)=\frac{1}{m}\sum_\limits{i=1}^m ||x^{(i)}-\mu_c^{(i)}||^2$

> c^(i)^: index of cluster to which example x^(i)^ is currently assigned
>
> $\mu_k$: cluster centroid k
>
> $\mu_c^{(i)}$: cluster centroid of cluster to which example x^(i)^ has been assigned

1. Randomly initialize K cluster centroid
2. Refine the cluster centroid 
   - Repeatedly assign examples to closest centroids: $\min_\limits{c^{(1)},\dots,c^{(m)}}J(c^{(1)},\dots,c^{(m)},\mu_1,\dots,\mu_K)$
   - Recompute the centroids based on the assignments: $\min_\limits{\mu_1,\dots,\mu_K}J(c^{(1)},\dots,c^{(m)},\mu_1,\dots,\mu_K)$

K-means algorithm will always converge to some final set of means for centroids

However, the solution may not always be ideal and depends on the initial setting of the centroids

Therefore, in practice the K-means algorithm is usually run a few times with different random initializations and choose the one with the lowest cost function value(distortion) 

##### choose k

- Elbow method


- Evaluate K means based on how well it performs on the later purpose

### Anomaly detection

------

Anomaly detection try to find brand new positive examples that may be unlike anything have seen before, while try to deccide if a future example is similar to the positive examples that already seen

✅Many differnet types of anomalies

✅Hard for any algorithm to learn from positive examples what the anomalies look like

✅future anomalies may nothing like any of the anomalous examples that have seen so far

feature choice based on $p(x)$:

- large for normal examples
- small for anomaly in cross validation set

### Dimensionality reduction

------

#### PCA(Principal Components Analysis)

$\text{Cov}(X,Y)=\frac{1}{n}\sum_\limits{i=1}^n(X_i-\bar{X})(Y_i-\bar{Y})=E[(X-EX)(Y-EY)]=E(XY)-EXEY$

$C_{i,j}=\text{Cov}(X_i,X_j)=\frac{1}{n}\sum_\limits{k=1}^n(X_{i,k}-\mu_i)(X_{j,k}-\mu_j)$

$\max_\limits{v}Var(Xv)\iff\max_\limits{v}v^TCov(X)v\iff\min_\limits{v}\sum_\limits{i=1}^n||x_i-(x_i^Tv)v||^2, v^Tv=1$

$Var(Y)=\frac{1}{n-1}\sum_\limits{i=1}^{n}(Y_i-\bar{Y})\xlongequal{\bar{Y}=0}\frac{1}{n-1}\sum_\limits{i=1}^{n}Y_i^2=\frac{1}{n-1}Y^TY\xlongequal{Y=Xv}\frac{1}{n-1}v^TX^TXv\xlongequal{Cov(X)=\frac{1}{n-1}X^TX}v^TCov(X)v$

$Var(Y)=v^TCov(X)v\xlongequal{C=Cov(X)}v^TCv\xlongequal{Cv=\lambda v}v^T\lambda v=\lambda v^Tv\xlongequal{v^Tv=1}\lambda$

> Since the data have been centered, the eigenvalue $\lambda$ obtained from the covariance matrix is exactly equal to the variance of the principal component.

##### SVD(Singular Value Decomposition)

$X=U\Sigma V^T$

> U (orthogonal matrix): rotates the standard basis to align with the left singular vectors
>
> Σ (diagonal matrix): sqaure diagonal matrix + variable-dimensional matrix; it changes dimensions and scales by singular values
>
> V (orthogonal matrix): rotates the right singular vectors back to align with the standard basis

##### Applications

- Visualization
- Data compression: reduce storage or transmission costs【outdated】
- Speeding: speeding up training of a supervised learning model【outdated】

## Deep Learning

### Neural Networks

> Origins: Algorithm that try to mimic the brain, used in the 1980s and resurgence from 2005
>
> Application: speech cognitive $\rightarrow$computer vision$\rightarrow$text(NLP)...

#### Terminology

notation ^[]^: neural network layer

input layer: the first layer of receiving raw data

output layer: the final layer producing prediction

hidden layer: the intermediate layers learning hierarchical features

neural network architecture: the overall design and structure of the network, typically the number of hidden units decreases as closer to the output layer

multilayer perceptron(MLP): fully-connected feedforward network

epochs: number of steps in gradient descent

dense layer: every neuron in a layer gets inputs(all the activation values) from the previous layer's outputs

convolutional layer: each neuron only looks at part of the previous layer's outputs for:

- Faster computation
- Need less training data(less prone to overfitting)

##### Activation equation

 $a^{[l]}_j=g(\vec{w}_j\cdot\vec{a}^{[l-1]}+b^{[l]}_j)$

layer `l`, unit(neuron) `j`, output of layer `a`, activation function `g`

##### Activation Function

| Type                      | Output Range | Activation Function             | Formula                   |
| ------------------------- | ------------ | ------------------------------- | ------------------------- |
| Binary classification     | $y=0,1$      | Sigmoid                         | $g(z) = z$                |
| Regression $\mathbb{R}$   | $y=+|-$      | Linear activation function      | $g(z)=\frac{1}{1+e^{-z}}$ |
| Regression $\mathbb{R}^+$ | $y\geq0$     | **ReLU**(Rectified Linear Unit) | $g(z)=max(0,z)$           |

ReLU is commonly used because and Why need activation functions:

- linear activation function is insufficient for non-linear problems
- ReLU computes faster than sigmoid
- flat regions in function slow down gradient descent(sigmoid becomes flat far away from zero)

> Don't use linear activations in hidden layers

##### Forward/Back Propagation

| Feature    | Forward Propagation                          | Back Propagation                                     |
| :--------- | :------------------------------------------- | :--------------------------------------------------- |
| Definition | Computing output to make predictions         | Computing gradients to tune parameters               |
| Direction  | Input → Output                               | Output → Input                                       |
| Operation  | Matrix multiplication and stores activations | Chain rule derivatives uses stored activations in FP |
| Steps      | N*P                                          | N                                                    |

#### Evaluation algorithm

$\text{AI}=\underbrace{\text{Code(algorithm/model)}}_{\text{conventioal model-centric}}+\underbrace{\text{Data}}_{\text{data-centric}}$

Full Cycle: Scope project$\longrightarrow$Collect data$\longrightarrow$Train model(error analysis, iterative improvement)$\longrightarrow$Deploy in production

Iterative loop of ML development: Choose architectrue$\longrightarrow$Train model$\longrightarrow$Diagnostics(bias-variance, error analysis)

##### Data training

data augmentation: modify an existing training example to create training examples

data synthesis: use artificial data inputs to create training examples

transfer learning: a model is reused as the starting point for a different but related task

1. Download neural network parameters pretrained on a large dataset with same input type
2. Further train(fine tune) the network on own data

> for low-level layers procedure: input$\longrightarrow$detect edges$\longrightarrow$dectect curves/basic shapes
>
> input has to be the same for pre-training and fine-tuning, for later training dataset isn't large 

supervised pretraining: training a model on a large, labeled dataset

fine tuning: a pretrained model and train on a new, smaller dataset

##### Model Diagnose

Error Analysis: Collect Errors$\longrightarrow$Categorize Errors$\longrightarrow$Measure Frequencies$\longrightarrow$Prioritize Fixes

> so long as training set isn't too large, a large neural network often has a low bias
>
> it hardly ever hurts to have a large neural network so long as regularize appropriately

##### Confusion Matrix

|            | Predicted 0    | Predicted 1    |
| ---------- | -------------- | -------------- |
| **True 0** | True negative  | False positive |
| **True 1** | False negative | True postitive |

Accuracy: $\frac{T}{T+F}$

Precision: $\frac{TP}{TP+FP}$

Recall: $\frac{TP}{TP+FN}$

| Threshold    | Precision    | Recall       |
| ------------ | ------------ | ------------ |
| $\uparrow$   | $\uparrow$   | $\downarrow$ |
| $\downarrow$ | $\downarrow$ | $\uparrow$   |

trade off precision and recall for $F_1$ score: $\frac{1}{\frac{1}{2}(\frac{1}{P}+\frac{1}{R})}=\frac{2PR}{P+R}$(harmonic mean—reciprocal sensitive to smaller value)

### Conclusion

| Decision Tree                                    | Neural Network                                               |
| ------------------------------------------------ | ------------------------------------------------------------ |
| ✅Work well on tabular(structured) data           | ✅Work well on all types of data, whether tabular(structured) or not |
| ✅Fast                                            | ✅works with transfer learning                                |
| ✅Small decision trees may be human interpretable | ✅it might be easier to string together multiple neural networks |
| ❌Not recommended for unstructured data           | ❌May be slower than a decision tree                          |



## Self-Supervised Learning

### Recommended System

1. Retrieval:
   - Generate large list of plausible item candidates
   - Combine retrieved items into list, removing duplicates and items already watched
2. Ranking
   - Take list retrieved and rank using learned model
   - Display ranked items to user

> Retrieve more items results in better performance, but slower recommendations, to analyse/optimize the trade-off, carry out offline experiments to see it

#### Collaborative filtering

Recommend items based on ratings of users who gave similar ratings as you

cost functon: $J(\mathbf{x}^{(1)},\dots,\mathbf{x}^{(s)},\mathbf{w}^{(1)},b^{(1)},\dots,\mathbf{w}^{(m)},b^{(m)})
=\frac{1}{2}\sum_\limits{(i,j):r(i,j)=1}(\mathbf{w}^{(j)}\cdot\mathbf{x}^{(i)}+b^{(j)}-y^{(i,j)})^2
+\underbrace{\frac{\lambda}{2}\sum_\limits{j=0}^{m}\sum_\limits{k=0}^{n}(\mathbf{w}_k^{(j)})^2
+\frac{\lambda}{2}\sum_\limits{j=0}^{s}\sum_\limits{k=0}^{n}(\mathbf{x}_k^{(i)})^2}_{\text{regularization}}\\
=\frac{1}{2}\sum_\limits{j=0}^{m}\sum_\limits{i=0}^{s}r(i,j)\cdot(\mathbf{w}^{(j)}\cdot\mathbf{x}^{(i)}+b^{(j)}-y^{(i,j)})^2+\text{reg}$

##### limitations

- cold start problem
- no side information about items or users

#### Content-based filtering

Recommend items based on features of user and item to find good match



## Reinforcement learning

choose a policy $\pi(s)=a$ that what action `a` to take in state `s` so as to maximize the expected return

> return: the sum of rewards that the system gets, but weighted by the discount factor $\gamma$, where rewards in the far future are weighted by the discount factor raised to a higher power
>
> policy: a function $\pi(s)=a$ mapping from states to actions that what actions `a` to take in a give state `s`
>
> for systems with negative rewards, it causes the algorithm to try to push out the negative rewards as far into the future as possible

#### Markov Decision Process(MDP)

the future only depends on the current state and not on anything that might have occurred prior, the future depends only on where you are now, not on how you got here

### State-action value function

$Q(s,a)$: start in state `s`, take action `a`, then behave optimally after that

The best possible return from state `s` is $\max_\limits{a}Q(s,a)$

#### Bellman Equation

$Q(s,a)=\underbrace{R(s)}_\text{immediate reward}+\underbrace{\gamma \max_\limits{a'}Q(s',a')}_\text{future optimally reward}$

Random(Stochastic) env: $Q(s,a)={R(s)}+\gamma E[\max_\limits{a'}Q(s',a')]$

### Algorithm

Initialize neural network randomly as guess of $Q(s,a)$

Repeat

- Take actions in environment, get $(s,a,R(s),s')$
- Store 10000 most recent $(s,a,R(s),s')$ tuples —**replay buffer** 
- Train netural network
  - Create training set of 10000 examples using $x=(s,a)$ and $y=R(s)+\gamma \max_\limits{a'}Q(s',a')$
  - Train $Q_{new}$ $\approx y$
- set $Q=Q_{new}$

#### $\epsilon$ - greedy policy

- **Exploitation(Greedy)**: with probability 1-$\epsilon$, pick the action `a` that $\max_\limits{a}Q(s,a)$ 
- **Exploration**: with probability $\epsilon$, pick the action `a` randomly

#### Soft update

Set $Q=\beta\cdot Q+(1-\beta)Q_{new}$ instead of $Q=Q_{new}$

### Applications

- Controlling robots
- Factory optimization
- Financial (stock) trading
- Playing games

### Limitations

- much easier to get to work in a simulation than a real situation
- Far fewer applicaitons than supervised and unsupervised learning