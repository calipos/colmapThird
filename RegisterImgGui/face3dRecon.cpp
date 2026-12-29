#include "log.h"
#include "opencv2/opencv.hpp"
#include <Eigen/Dense>
#include <Eigen/SVD>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>
namespace recon
{
    using MatrixX64 = Eigen::Matrix<std::int64_t, Eigen::Dynamic, Eigen::Dynamic>;
    template <typename Dtype>
    bool parseDataFromArray(const std::vector<std::uint8_t> &arrayData, Eigen::Matrix<Dtype, Eigen::Dynamic, Eigen::Dynamic> &data,
                            const std::vector<std::uint32_t> &exceptShape)
    {
        if (arrayData.size() < 8)
        {
            LOG_ERR_OUT << "read error in length";
            return false;
        }
        if (arrayData[0] != 'N' || arrayData[1] != 'A' || arrayData[2] != 'R' || arrayData[3] != 'R')
        {
            LOG_ERR_OUT << "read error in magic number";
            return false;
        }
        int endian = arrayData[4];
        if (endian < 0 || endian > 1)
        {
            LOG_ERR_OUT << "read error in endian ";
            return false;
        }
        int ndim = arrayData[5];
        std::uint32_t elementCnt = 1;
        std::uint32_t elementCntExp = 1;
        for (auto v : exceptShape)
        {
            elementCntExp *= v;
        }
        for (size_t i = 0; i < ndim; i++)
        {
            std::uint32_t dim = *(std::uint32_t *)(&arrayData[6 + i * sizeof(std::uint32_t)]);
            elementCnt *= dim;
        }
        if (elementCntExp != elementCnt)
        {
            LOG_ERR_OUT << "read error in elementCnt ";
            return false;
        }
        int dataType = arrayData[6 + ndim * sizeof(int)];
        constexpr int elemSizeof = []() -> int
        {
            if constexpr (std::is_same_v<Dtype, int>) return sizeof(int);
            else if constexpr (std::is_same_v<Dtype, float>) return sizeof(float);
            else if constexpr (std::is_same_v<Dtype, std::int64_t>) return sizeof(std::int64_t);
            else return 0; // 不支持的 Dtype
        }();
        constexpr int expectedType = []() -> int
        {
            if constexpr (std::is_same_v<Dtype, int>) return 2;
            else if constexpr (std::is_same_v<Dtype, float>) return 0;
            else if constexpr (std::is_same_v<Dtype, std::int64_t>) return 3;
            else return -1; // 不支持的 Dtype
        }();
        if (dataType != expectedType)
        {
            LOG_ERR_OUT << "read error in dataType, expected " << expectedType << ", got " << dataType;
            return false;
        }
        if (arrayData.size() != elemSizeof * elementCntExp + sizeof(std::uint32_t) * ndim + 7)
        {
            LOG_ERR_OUT << "arrayData length error  , expected " << elemSizeof * elementCntExp + sizeof(std::uint32_t) * ndim + 7 << ", got "
                        << arrayData.size();
            return false;
        }
        Eigen::Map<const Eigen::Matrix<Dtype, Eigen::Dynamic, Eigen::Dynamic>> raw(
            reinterpret_cast<const Dtype *>(&arrayData[7 + ndim * sizeof(std::uint32_t)]), exceptShape[1], exceptShape[0]);
        data = raw.transpose();
        return true;
    }
    class Bfm2009
    {
      public:
        Bfm2009() {}
        bool load(const std::filesystem::path &path)
        {
            std::fstream fin(path, std::ios::in | std::ios::binary);
            int read_cnt = 0;
            fin.read(reinterpret_cast<char *>(&read_cnt), sizeof(read_cnt));
            if (fin.gcount() != sizeof(read_cnt) || read_cnt <= 7)
            {
                LOG_ERR_OUT << "read error in read_cnt";
                return false;
            }
            else
            {
                std::vector<std::uint8_t> arrayData(read_cnt);
                fin.read(reinterpret_cast<char *>(&arrayData[0]), read_cnt);
                if (fin.gcount() != read_cnt) // ← 见第 3 点
                {
                    LOG_ERR_OUT << "read error in block data";
                    return false;
                }
                bool ret = parseDataFromArray(arrayData, mean_shape, mean_shape_shape);
                if (!ret) { return ret; }
            }
            read_cnt = 0;
            fin.read(reinterpret_cast<char *>(&read_cnt), sizeof(read_cnt));
            if (fin.gcount() != sizeof(read_cnt) || read_cnt <= 7)
            {
                LOG_ERR_OUT << "read error in read_cnt";
                return false;
            }
            else
            {
                std::vector<std::uint8_t> arrayData(read_cnt);
                fin.read(reinterpret_cast<char *>(&arrayData[0]), read_cnt);
                if (fin.gcount() != read_cnt) // ← 见第 3 点
                {
                    LOG_ERR_OUT << "read error in block data";
                    return false;
                }
                bool ret = parseDataFromArray(arrayData, id_base, id_base_shape);
                if (!ret) { return ret; }
            }
            read_cnt = 0;
            fin.read(reinterpret_cast<char *>(&read_cnt), sizeof(read_cnt));
            if (fin.gcount() != sizeof(read_cnt) || read_cnt <= 7)
            {
                LOG_ERR_OUT << "read error in read_cnt";
                return false;
            }
            else
            {
                std::vector<std::uint8_t> arrayData(read_cnt);
                fin.read(reinterpret_cast<char *>(&arrayData[0]), read_cnt);
                if (fin.gcount() != read_cnt) // ← 见第 3 点
                {
                    LOG_ERR_OUT << "read error in block data";
                    return false;
                }
                bool ret = parseDataFromArray(arrayData, exp_base, exp_base_shape);
                if (!ret) { return ret; }
            }
            read_cnt = 0;
            fin.read(reinterpret_cast<char *>(&read_cnt), sizeof(read_cnt));
            if (fin.gcount() != sizeof(read_cnt) || read_cnt <= 7)
            {
                LOG_ERR_OUT << "read error in read_cnt";
                return false;
            }
            else
            {
                std::vector<std::uint8_t> arrayData(read_cnt);
                fin.read(reinterpret_cast<char *>(&arrayData[0]), read_cnt);
                if (fin.gcount() != read_cnt) // ← 见第 3 点
                {
                    LOG_ERR_OUT << "read error in block data";
                    return false;
                }
                bool ret = parseDataFromArray(arrayData, mean_tex, mean_tex_shape);
                if (!ret) { return ret; }
            }
            read_cnt = 0;
            fin.read(reinterpret_cast<char *>(&read_cnt), sizeof(read_cnt));
            if (fin.gcount() != sizeof(read_cnt) || read_cnt <= 7)
            {
                LOG_ERR_OUT << "read error in read_cnt";
                return false;
            }
            else
            {
                std::vector<std::uint8_t> arrayData(read_cnt);
                fin.read(reinterpret_cast<char *>(&arrayData[0]), read_cnt);
                if (fin.gcount() != read_cnt) // ← 见第 3 点
                {
                    LOG_ERR_OUT << "read error in block data";
                    return false;
                }
                bool ret = parseDataFromArray(arrayData, tex_base, tex_base_shape);
                if (!ret) { return ret; }
            }
            read_cnt = 0;
            fin.read(reinterpret_cast<char *>(&read_cnt), sizeof(read_cnt));
            if (fin.gcount() != sizeof(read_cnt) || read_cnt <= 7)
            {
                LOG_ERR_OUT << "read error in read_cnt";
                return false;
            }
            else
            {
                std::vector<std::uint8_t> arrayData(read_cnt);
                fin.read(reinterpret_cast<char *>(&arrayData[0]), read_cnt);
                if (fin.gcount() != read_cnt) // ← 见第 3 点
                {
                    LOG_ERR_OUT << "read error in block data";
                    return false;
                }
                bool ret = parseDataFromArray(arrayData, point_buf, point_buf_shape);
                if (!ret) { return ret; }
            }
            read_cnt = 0;
            fin.read(reinterpret_cast<char *>(&read_cnt), sizeof(read_cnt));
            if (fin.gcount() != sizeof(read_cnt) || read_cnt <= 7)
            {
                LOG_ERR_OUT << "read error in read_cnt";
                return false;
            }
            else
            {
                std::vector<std::uint8_t> arrayData(read_cnt);
                fin.read(reinterpret_cast<char *>(&arrayData[0]), read_cnt);
                if (fin.gcount() != read_cnt) // ← 见第 3 点
                {
                    LOG_ERR_OUT << "read error in block data";
                    return false;
                }
                bool ret = parseDataFromArray(arrayData, face_buf, face_buf_shape);
                if (!ret) { return ret; }
            }
            read_cnt = 0;
            fin.read(reinterpret_cast<char *>(&read_cnt), sizeof(read_cnt));
            if (fin.gcount() != sizeof(read_cnt) || read_cnt <= 7)
            {
                LOG_ERR_OUT << "read error in read_cnt";
                return false;
            }
            else
            {
                std::vector<std::uint8_t> arrayData(read_cnt);
                fin.read(reinterpret_cast<char *>(&arrayData[0]), read_cnt);
                if (fin.gcount() != read_cnt) // ← 见第 3 点
                {
                    LOG_ERR_OUT << "read error in block data";
                    return false;
                }
                bool ret = parseDataFromArray(arrayData, keypoints, keypoints_shape);
                if (!ret) { return ret; }
            }
            {
                // recenter mean_shape
                const int N = mean_shape.rows();
                const int D = 3;
                const int P = N / D;
                Eigen::MatrixXf pts = Eigen::Map<Eigen::MatrixXf>(mean_shape.data(), D, P);
                Eigen::VectorXf col_mean = pts.rowwise().mean();
                pts.colwise() -= col_mean;
                mean_shape = Eigen::Map<Eigen::MatrixXf>(pts.data(), N, 1);
            }
            return true;
        };
        ~Bfm2009() {};
        int compute_for_render(const float *const coeffs, Eigen::MatrixX3f &facePts, Eigen::MatrixX3f &faceTexture, Eigen::MatrixX3f &faceColor)
        {
            Eigen::VectorXf id_coeffs = Eigen::Map<const Eigen::VectorXf>(coeffs, 80);
            Eigen::VectorXf exp_coeffs = Eigen::Map<const Eigen::VectorXf>(coeffs + 80, 64);
            Eigen::VectorXf tex_coeffs = Eigen::Map<const Eigen::VectorXf>(coeffs + 144, 80);
            Eigen::VectorXf gammas = Eigen::Map<const Eigen::VectorXf>(coeffs + 227, 27);
            Eigen::Vector3f translations = Eigen::Map<const Eigen::RowVector3f>(coeffs + 254, 3);
            Eigen::VectorXf face_shape_v = mean_shape + id_base * id_coeffs + exp_base * exp_coeffs;
            Eigen::Map<Eigen::Matrix3Xf> face_shape(face_shape_v.data(), 3, 35709);
            Eigen::Matrix3f rotationMatrix;
            {
                float roll = coeffs[224], pitch = coeffs[225], yaw = coeffs[226];
                Eigen::AngleAxisf rollAngle(roll, Eigen::Vector3f::UnitX());
                Eigen::AngleAxisf pitchAngle(pitch, Eigen::Vector3f::UnitY());
                Eigen::AngleAxisf yawAngle(yaw, Eigen::Vector3f::UnitZ());
                rotationMatrix = (yawAngle * pitchAngle * rollAngle).toRotationMatrix();
            }
            {
                Eigen::Matrix3Xf face_shape_transformed = rotationMatrix * face_shape;
                face_shape_transformed.colwise() += translations;
                facePts = face_shape_transformed.transpose();
            }
            {
                Eigen::VectorXf face_texture_v = (mean_tex + tex_base * tex_coeffs) * 0.00390625;
                Eigen::Map<Eigen::Matrix3Xf> face_texture(face_texture_v.data(), 3, 35709);
                faceTexture = face_texture.transpose();
            }
            {
                Eigen::Matrix3Xf pts_norm(3, 35709);
                Eigen::Matrix3Xf face_norm(3, 70790);
                for (size_t i = 0; i < 70789; i++)
                {
                    std::int64_t f1 = face_buf(i, 0);
                    std::int64_t f2 = face_buf(i, 1);
                    std::int64_t f3 = face_buf(i, 2);
                    Eigen::Vector3f v1 = face_shape.col(f1);
                    Eigen::Vector3f v2 = face_shape.col(f2);
                    Eigen::Vector3f v3 = face_shape.col(f3);
                    Eigen::Vector3f e1 = v1 - v2;
                    Eigen::Vector3f e2 = v2 - v3;
                    face_norm.col(i) = e1.cross(e2).normalized();
                }
                face_norm.col(70789) = Eigen::Vector3f::Zero();
                for (size_t i = 0; i < 35709; i++)
                {
                    Eigen::Vector3f n(0, 0, 0);
                    for (size_t j = 0; j < 8; j++)
                    {
                        std::int64_t ii = point_buf(i, j);
                        n += face_norm.col(ii);
                    }
                    pts_norm.col(i) = n.normalized();
                }
                Eigen::Matrix3Xf pts_norm_roted = rotationMatrix * pts_norm;
                Eigen::Vector3f SphereHarmonyA(3.141592653589793, 3.6275987284684357, 2.221441469079183);
                Eigen::Vector3f SphereHarmonyC(0.28209479177387814, 0.4886025119029199, 1.0925484305920792);
                Eigen::MatrixXf Y(35709, 9);
                float y0 = SphereHarmonyA[0] * SphereHarmonyC[0];
                float y1 = -SphereHarmonyA[1] * SphereHarmonyC[1];
                float y2 = SphereHarmonyA[1] * SphereHarmonyC[1];
                float y3 = -SphereHarmonyA[1] * SphereHarmonyC[1];
                float y4 = SphereHarmonyA[2] * SphereHarmonyC[2];
                float y5 = -SphereHarmonyA[2] * SphereHarmonyC[2];
                float y6 = 0.5 * SphereHarmonyA[2] * SphereHarmonyC[2] / 1.7320508075688772935274463415059;
                float y7 = -SphereHarmonyA[2] * SphereHarmonyC[2];
                float y8 = 0.5 * SphereHarmonyA[2] * SphereHarmonyC[2];
                for (size_t i = 0; i < 35709; i++)
                {
                    Y(i, 0) = y0;
                    Y(i, 1) = y1 * pts_norm_roted(1, i);
                    Y(i, 2) = y2 * pts_norm_roted(2, i);
                    Y(i, 3) = y3 * pts_norm_roted(0, i);
                    Y(i, 4) = y4 * pts_norm_roted(0, i) * pts_norm_roted(1, i);
                    Y(i, 5) = y5 * pts_norm_roted(1, i) * pts_norm_roted(2, i);
                    Y(i, 6) = y6 * (3 * pts_norm_roted(2, i) * pts_norm_roted(2, i) - 1);
                    Y(i, 7) = y7 * pts_norm_roted(0, i) * pts_norm_roted(2, i);
                    Y(i, 8) = y8 * (pts_norm_roted(0, i) * pts_norm_roted(0, i) - pts_norm_roted(1, i) * pts_norm_roted(1, i));
                }
                Eigen::VectorXf gammaX(9);
                Eigen::VectorXf gammaY(9);
                Eigen::VectorXf gammaZ(9);
                for (size_t i = 0; i < 9; i++)
                {
                    gammaX[i] = gammas[i] + init_lit[i];
                    gammaY[i] = gammas[i + 9] + init_lit[i];
                    gammaZ[i] = gammas[i + 18] + init_lit[i];
                }
                faceColor.resize(35709, 3);
                faceColor.col(0) = Y * gammaX;
                faceColor.col(1) = Y * gammaY;
                faceColor.col(2) = Y * gammaZ;
                faceColor.array() *= faceTexture.array();
            }
            return 0;
        }
        void saveMatrixTxt(const Eigen::MatrixX3f &mat0, const Eigen::MatrixX3f &mat1, const std::string &path)
        {
            std::ofstream ofs(path);
            if (!ofs.is_open()) return;
            ofs << std::setprecision(9); // 保证 float 精度不丢失
            for (int i = 0; i < mat0.rows(); ++i)
            {
                ofs << "v " << mat0(i, 0) << " " << mat0(i, 1) << " " << mat0(i, 2) << " " << mat1(i, 0) << " " << mat1(i, 1) << " " << mat1(i, 2) << '\n';
            }
            for (size_t i = 0; i < 70789; i++)
            {
                ofs << "f " << face_buf(i, 0) + 1 << " " << face_buf(i, 1) + 1 << " " << face_buf(i, 2) + 1 << std::endl;
            }
        }
        Eigen::MatrixXf mean_shape;
        Eigen::MatrixXf id_base;
        Eigen::MatrixXf exp_base;
        Eigen::MatrixXf mean_tex;
        Eigen::MatrixXf tex_base;
        MatrixX64 point_buf;
        MatrixX64 face_buf;
        MatrixX64 keypoints;
        static const std::vector<std::uint32_t> mean_shape_shape;
        static const std::vector<std::uint32_t> id_base_shape;
        static const std::vector<std::uint32_t> exp_base_shape;
        static const std::vector<std::uint32_t> mean_tex_shape;
        static const std::vector<std::uint32_t> tex_base_shape;
        static const std::vector<std::uint32_t> point_buf_shape;
        static const std::vector<std::uint32_t> face_buf_shape;
        static const std::vector<std::uint32_t> keypoints_shape;
        static const std::vector<float> init_lit; // light?
    };
    const std::vector<std::uint32_t> Bfm2009::mean_shape_shape = {107127, 1};
    const std::vector<std::uint32_t> Bfm2009::id_base_shape = {107127, 80};
    const std::vector<std::uint32_t> Bfm2009::exp_base_shape = {107127, 64};
    const std::vector<std::uint32_t> Bfm2009::mean_tex_shape = {107127, 1};
    const std::vector<std::uint32_t> Bfm2009::tex_base_shape = {107127, 80};
    const std::vector<std::uint32_t> Bfm2009::point_buf_shape = {35709, 8};
    const std::vector<std::uint32_t> Bfm2009::face_buf_shape = {70789, 3};
    const std::vector<std::uint32_t> Bfm2009::keypoints_shape = {68, 1};
    const std::vector<float> Bfm2009::init_lit = {0.8, 0, 0, 0, 0, 0, 0, 0, 0};
    std::vector<cv::Point3f> getStandardLandmarks()
    {
        return std::vector<cv::Point3f>{
            {-0.31148657, 0.29036078,  0.13377953},
            {0.30979887,  0.28972036,  0.13179526},
            {0.0032535,   -0.04617932, 0.55244243},
            {-0.25216928, -0.38133916, 0.22405732},
            {0.2484662,   -0.38128236, 0.22235769}
        };
    }
    int readLandmark(const std::filesystem::path &path, std::vector<cv::Point2f> &landmarks)
    {
        landmarks.clear();
        if (!std::filesystem::exists(path))
        {
            LOG_WARN_OUT << "not found : " << path;
            return -1;
        }
        landmarks.reserve(5);
        std::fstream fin(path, std::ios::in);
        std::string line;
        int lineNumber = 0;
        while (std::getline(fin, line))
        {
            ++lineNumber;
            // 跳过空行
            if (line.find_first_not_of(" \t\r\n") == std::string::npos) { continue; }
            std::istringstream iss(line);
            float x, y;
            if (!(iss >> x >> y)) { continue; }
            landmarks.emplace_back(x, y);
        }
        fin.close();
        return 0;
    }
    int resizeCropImg(const cv::Mat &ori, cv::Mat &out, std::vector<cv::Point2f> &landmarks, const Eigen::Vector2f &t, double s, cv::Mat &mask,
                      const cv::Size &target_size = cv::Size(224, 224))
    {
        int w0 = ori.cols;
        int h0 = ori.rows;
        int w = w0 * s;
        int h = h0 * s;
        int left = (w * 0.5 - target_size.width * 0.5 + (t[0] - w0 * 0.5) * s);
        int right = left + target_size.width;
        int up = (h * 0.5 - target_size.height * 0.5 + (h0 * 0.5 - t[1]) * s);
        int below = up + target_size.height;
        cv::resize(ori, out, cv::Size(w, h));
        out = out(cv::Rect(cv::Point(left, up), cv::Point(right, below)));
        if (!mask.empty())
        {
            cv::resize(mask, mask, cv::Size(w, h));
            mask = mask(cv::Rect(cv::Point(left, up), cv::Point(right, below)));
        }
        for (auto &d : landmarks)
        {
            d.x = s * (d.x - t[0] + w0 * 0.5) - w * 0.5 + target_size.width * 0.5;
            d.y = s * (d.y - t[1] + h0 * 0.5) - h * 0.5 + target_size.height * 0.5;
        }
        return 0;
    }
    int figureRt(const std::vector<cv::Point2f> &imgLandmarks, float &s, Eigen::Vector2f &t)
    {
        const std::vector<cv::Point3f> &standardPts = getStandardLandmarks();
        if (imgLandmarks.size() < 3 || imgLandmarks.size() != standardPts.size())
        {
            LOG_ERR_OUT << "imgLandmarks.size() < 3 || imgLandmarks.size() != standardPts.size()";
            return -1;
        }
        int pointCnt = imgLandmarks.size();
        Eigen::MatrixXf A = Eigen::MatrixXf::Zero(2 * pointCnt, 8);
        Eigen::VectorXf b(2 * pointCnt);
        for (size_t i = 0; i < pointCnt; i++)
        {
            A(2 * i, 0) = standardPts[i].x;
            A(2 * i + 1, 4) = standardPts[i].x;
            A(2 * i, 1) = standardPts[i].y;
            A(2 * i + 1, 5) = standardPts[i].y;
            A(2 * i, 2) = standardPts[i].z;
            A(2 * i + 1, 6) = standardPts[i].z;
            A(2 * i, 3) = 1;
            A(2 * i + 1, 7) = 1;
            b[2 * i] = imgLandmarks[i].x;
            b[2 * i + 1] = imgLandmarks[i].y;
        }
        Eigen::VectorXf k = A.bdcSvd(Eigen::ComputeThinU | Eigen::ComputeThinV).solve(b);
        Eigen::Vector3f R1(k[0], k[1], k[2]);
        Eigen::Vector3f R2(k[4], k[5], k[6]);
        s = (R1.norm() + R2.norm()) * 0.5;
        t = Eigen::Vector2f(k[3], k[7]);
        return 0;
    }
    int alignImage(cv::Mat &ori, cv::Mat &out, cv::Mat &mask, std::vector<cv::Point2f> &landmarks)
    {
        {
            cv::Rect bbox = cv::boundingRect(landmarks);
            int leftExt = bbox.x < 2 * bbox.width ? 2 * bbox.width - bbox.x + 1 : 0;
            int upExt = bbox.y < 2 * bbox.height ? 2 * bbox.height - bbox.y + 1 : 0;
            int rightExt = bbox.x + 2 * bbox.width < ori.cols ? 0 : bbox.x + 2 * bbox.width - ori.cols + 1;
            int belowExt = bbox.y + 2 * bbox.height < ori.rows ? 0 : bbox.y + 2 * bbox.height - ori.rows + 1;
            for (auto &d : landmarks)
            {
                d.x += leftExt;
                d.y += upExt;
            }
            cv::Mat oriExt;
            cv::copyMakeBorder(ori, oriExt, upExt, belowExt, leftExt, rightExt, cv::BORDER_CONSTANT, cv::Scalar(255, 255, 255));
            ori = oriExt;
        }
        int w0 = ori.cols;
        int h0 = ori.rows;
        // imgLandmarks need inverse y-coord
        std::vector<cv::Point2f> landmarks_y_inverse(landmarks.size());
        for (size_t i = 0; i < landmarks.size(); i++)
        {
            landmarks_y_inverse[i] = landmarks[i];
            landmarks_y_inverse[i].y = h0 - 1 - landmarks_y_inverse[i].y;
        }
        float s = 0;
        Eigen::Vector2f t;
        int figureRet = figureRt(landmarks_y_inverse, s, t);
        if (figureRet != 0) { return figureRet; }
        double rescale_factor = 102;
        s = rescale_factor / s;
        int cropRet = resizeCropImg(ori, out, landmarks_y_inverse, t, s, mask);
        return 0;
    }
} // namespace recon
int test_recon()
{
    std::filesystem::path faceStructDataPath = "../models/bfm2009/selfdef.bin";
    if (!std::filesystem::exists(faceStructDataPath))
    {
        LOG_ERR_OUT << "not found faceStructDataPath";
        return -1;
    }
    recon::Bfm2009 faceStruct;
    faceStruct.load(faceStructDataPath);
    std::string modelPath = "../models/facerecon.onnx";
    cv::dnn::Net net = cv::dnn::readNetFromONNX(modelPath);
    std::vector<std::string> layerNames = net.getLayerNames();
    std::cout << "Total layers: " << layerNames.size() << std::endl;
    for (size_t i = 0; i < layerNames.size(); ++i)
    {
        std::cout << i << ": " << layerNames[i] << std::endl;
    }
    std::vector<cv::Point2f> landmark;
    int loadLandmarkRet = recon::readLandmark("D:/repo/colmapThird/data/a/result3/images/00000.jpg.txt", landmark);
    if (loadLandmarkRet != 0 || landmark.size() != 5) { LOG_ERR_OUT << "loadLandmarkRet != 0 || landmark.size() != 5 : " << landmark.size(); }
    cv::Mat img = cv::imread("D:/repo/colmapThird/data/a/result3/images/00000.jpg");
    cv::Mat alignedImg;
    cv::Mat mask;
    recon::alignImage(img, alignedImg, mask, landmark);
    if (img.empty())
    {
        std::cerr << "Error: Could not load image!" << std::endl;
        return -1;
    }
    cv::Mat blob;
    cv::dnn::blobFromImage(alignedImg, blob,
                           1.0 / 255.0,        // scalefactor: 除以 255
                           cv::Size(224, 224), // size
                           cv::Scalar(),       // mean: 不减去均值
                           true,               // swapRB: 保持 BGR; 如需要 RGB 改为 true
                           false,              // crop
                           CV_32F              // 输出 float
    );
    net.setInput(blob);
    std::vector<cv::Mat> outputs;
    net.forward(outputs);
    Eigen::MatrixX3f pred_vertex;
    Eigen::MatrixX3f pred_vertex_texture;
    Eigen::MatrixX3f faceColor;
    faceStruct.compute_for_render((float *)outputs[0].data, pred_vertex, pred_vertex_texture, faceColor);
    faceStruct.saveMatrixTxt(pred_vertex, faceColor, "pred_vertex.obj");
    return 0;
}