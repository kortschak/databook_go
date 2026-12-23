//go:generate bash -c "rm -f CH03_SEC05_2_LASSO*.png"
//go:generate gd -o CH03_SEC05_2_LASSO.md CH03_SEC05_2_LASSO.go

package main

import (
	"fmt"
	"image/color"
	"log"
	"math"
	"math/rand"
	"slices"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/gonum/stat"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	rnd := rand.New(rand.NewSource(1))
	const rows, cols = 100, 10
	a := mat.NewDense(rows, cols, nil) // Matrix of possible predictors
	a.Apply(func(_, _ int, _ float64) float64 { return rnd.NormFloat64() }, a)
	x := mat.NewVecDense(cols, []float64{0, 0, 1, 0, 0, 0, -1, 0, 0, 0}) // Two nonzero predictors
	var b mat.VecDense
	b.MulVec(a, x)
	for i := 0; i < rows; i++ {
		b.SetVec(i, b.AtVec(i)+2*rnd.NormFloat64())
	}

	var xL2 mat.VecDense
	err := xL2.SolveVec(a, &b)
	if err != nil {
		log.Fatal(err)
	}

	/*{md}
	Gonum does not provide the lasso, so it is implemented by coordinate descent
	in the helper code below along with the cross-validation used to choose
	`alpha`.
	*/

	const folds = 10
	alphas := floats.LogSpan(make([]float64, 30), 1e-4, math.Pow(10, -0.5))
	scores := make([]float64, len(alphas))
	upper := make([]float64, len(alphas))
	lower := make([]float64, len(alphas))
	for i, alpha := range alphas {
		fold := crossValidate(a, &b, alpha, folds)
		stdErr := math.Sqrt(stat.PopVariance(fold, nil) / folds)
		scores[i] = stat.Mean(fold, nil)
		upper[i] = scores[i] + stdErr
		lower[i] = scores[i] - stdErr
	}
	best := floats.MaxIdx(scores)

	p := plot.New()
	p.X.Label.Text = "alpha"
	p.Y.Label.Text = "CV score +/- std error"
	p.X.Scale = plot.InvertedScale{Normalizer: plot.LogScale{}}
	p.X.Tick.Marker = plot.LogTicks{Prec: -1}
	black := color.RGBA{A: 255}
	dashes := []vg.Length{4, 2}
	upperLine := line(alphas, upper, black)
	upperLine.LineStyle.Dashes = dashes
	lowerLine := line(alphas, lower, black)
	lowerLine.LineStyle.Dashes = dashes
	bestLine := line([]float64{alphas[0], alphas[len(alphas)-1]}, []float64{scores[best], scores[best]}, color.Gray{Y: 128})
	bestLine.LineStyle.Dashes = dashes
	p.Add(
		band(alphas, lower, upper, color.Gray{Y: 230}),
		upperLine, lowerLine, bestLine,
		line(alphas, scores, color.RGBA{R: 255, A: 255}),
	)
	c := vgimg.New(15*vg.Centimeter, 15*vg.Centimeter)
	p.Draw(draw.New(c))
	show.PNG(c.Image(), "", "")

	// Fit with the best alpha, then remove the bias by fitting only the
	// chosen predictors by least squares
	xL1, _ := lasso(a, &b, alphas[best])
	xL1DeBiased := make([]float64, cols)
	var chosen []int
	for j, v := range xL1 {
		if v != 0 {
			chosen = append(chosen, j)
		}
	}
	if len(chosen) != 0 {
		sub := mat.NewDense(rows, len(chosen), nil)
		for i, j := range chosen {
			sub.SetCol(i, mat.Col(nil, j, a))
		}
		var fit mat.VecDense
		err = fit.SolveVec(sub, &b)
		if err != nil {
			log.Fatal(err)
		}
		for i, j := range chosen {
			xL1DeBiased[j] = fit.AtVec(i)
		}
	}

	fmt.Printf("best alpha: %.3g\n", alphas[best])
	fmt.Printf("x:             % .2f\n", x.RawVector().Data)
	fmt.Printf("L2:            % .2f\n", xL2.RawVector().Data)
	fmt.Printf("L1:            % .2f\n", xL1)
	fmt.Printf("L1 (debiased): % .2f\n", xL1DeBiased)
}

/*{md}
The code below is helper code only.
*/

// crossValidate returns the coefficient of determination of a lasso fit for each
// of the given number of folds, using a fit to the remaining rows of a and b. The
// number of rows must be a multiple of folds.
func crossValidate(a *mat.Dense, b *mat.VecDense, alpha float64, folds int) []float64 {
	rows, cols := a.Dims()
	n := rows / folds
	scores := make([]float64, folds)
	for k := range scores {
		trainA := mat.NewDense(rows-n, cols, nil)
		trainB := mat.NewVecDense(rows-n, nil)
		var test []int
		for i, r := 0, 0; i < rows; i++ {
			if i/n == k {
				test = append(test, i)
				continue
			}
			trainA.SetRow(r, a.RawRowView(i))
			trainB.SetVec(r, b.AtVec(i))
			r++
		}

		x, intercept := lasso(trainA, trainB, alpha)
		want := make([]float64, n)
		got := make([]float64, n)
		for i, r := range test {
			want[i] = b.AtVec(r)
			got[i] = floats.Dot(a.RawRowView(r), x) + intercept
		}
		scores[k] = stat.RSquaredFrom(got, want, nil)
	}
	return scores
}

// lasso returns the x and intercept that minimize
//
//	|a*x + intercept - b|₂²/(2n) + alpha*|x|₁
//
// where n is the number of rows in a. This is the function minimized by
// scikit-learn's Lasso.
func lasso(a *mat.Dense, b *mat.VecDense, alpha float64) (x []float64, intercept float64) {
	const (
		tol     = 1e-10
		maxIter = 10000
	)

	// Center the data so that the intercept can be found separately.
	rows, cols := a.Dims()
	features := make([][]float64, cols)
	means := make([]float64, cols)
	for j := range features {
		features[j] = mat.Col(nil, j, a)
		means[j] = stat.Mean(features[j], nil)
		floats.AddConst(-means[j], features[j])
	}
	resid := mat.Col(nil, 0, b)
	bMean := stat.Mean(resid, nil)
	floats.AddConst(-bMean, resid)

	x = make([]float64, cols)
	for i := 0; i < maxIter; i++ {
		var change float64
		for j, f := range features {
			// Find the best value for x[j] with the others fixed.
			norm := floats.Dot(f, f)
			v := shrink(floats.Dot(f, resid)+norm*x[j], alpha*float64(rows)) / norm
			floats.AddScaled(resid, x[j]-v, f)
			change = math.Max(change, math.Abs(v-x[j]))
			x[j] = v
		}
		if change < tol {
			return x, bMean - floats.Dot(means, x)
		}
	}
	log.Fatalf("lasso did not converge for alpha=%v", alpha)
	return nil, 0
}

// shrink returns x moved towards zero by tau, stopping at zero.
func shrink(x, tau float64) float64 {
	if math.Abs(x) <= tau {
		return 0
	}
	return x - math.Copysign(tau, x)
}

func line(x, y []float64, col color.Color) *plotter.Line {
	l, err := plotter.NewLine(slicesToXYs(x, y))
	if err != nil {
		log.Fatal(err)
	}
	l.LineStyle.Color = col
	return l
}

// band returns the filled area between lower and upper.
func band(x, lower, upper []float64, col color.Color) *plotter.Polygon {
	edge := slicesToXYs(x, lower)
	top := slicesToXYs(x, upper)
	slices.Reverse(top)
	p, err := plotter.NewPolygon(append(edge, top...))
	if err != nil {
		log.Fatal(err)
	}
	p.Color = col
	p.LineStyle.Width = 0
	return p
}

func slicesToXYs(x, y []float64) plotter.XYs {
	if len(x) != len(y) {
		log.Fatalf("mismatched data lengths %d != %d", len(x), len(y))
	}
	xy := make(plotter.XYs, len(x))
	for i := range x {
		xy[i] = plotter.XY{X: x[i], Y: y[i]}
	}
	return xy
}
